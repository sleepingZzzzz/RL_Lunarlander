"""Run the approved LunarLander first-layer comparisons, one seed per process.

Use --check to validate inputs, --all to run or resume verified tasks.
The scheduler never removes old attempts or automatically retries a failed run.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"
BATCH = ROOT / "results" / "first_layer"
HISTORICAL = {
    1: "20260510_234231_seedcmp_buffer",
    2: "20260511_120026_seedcmp_buffer_smoothL1loss",
    3: "20260511_161132_seedcmp_SOTA1_greedy_patient_multievals_smoothL1clip",
    9: "20260511_171410_seedcmp_SOTA1+dueling",
    10: "20260511_211747_seedcmp_SOTA+Nstep",
    11: "20260511_195018_seedcmp_SOTA1+PER",
}
REUSE = {(1, 42): "20261221_025519_test", (4, 42): "20261221_023118_quick"}
ORDER = (4, 1, 2, 3, 5, 9, 10, 11, 6, 7, 8)
SCENES = np.arange(1500001, 1500201)
BAD_NUMBER = re.compile(r"(?i)\b(?:nan|inf|infinity)\b")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash():
    sha = hashlib.sha256()
    for path in [ROOT / "main.py", *sorted((ROOT / "src").rglob("*.py"))]:
        sha.update(path.relative_to(ROOT).as_posix().encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def make_plan():
    base = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    src = source_hash()
    reference = read(RUNS / REUSE[4, 42] / "config_snapshot.json")
    require(read(RUNS / REUSE[4, 42] / "runtime.json")["python_source_sha256"] == src,
            "Training source differs from the verified pilot")
    require(base["env_id"] == reference["env_id"] == "LunarLander-v3", "Wrong environment")
    require(base["training"] == reference["training"],
            "Training configuration differs from the approved protocol")
    require(base["evaluation"]["panels"]["debug"] == {"test_seed": 1500000, "n_episodes": 200},
            "Unexpected development panel")
    plan = []
    for exp in ORDER:
        for seed in range(42, 45 if exp == 11 else 47):
            key = f"exp{exp:02d}_seed{seed}"
            cfg = deepcopy(base)
            cfg.update(seed=seed, device="auto")
            cfg["training"].update(
                loss="mse" if exp in (1, 4) else "smooth_l1",
                grad_clip_norm=0.0 if exp in (1, 4) else 5.0,
                dueling=exp in (6, 9), use_n_step=exp in (7, 10),
                prioritized_replay=exp in (8, 11),
            )
            cfg["evaluation"].update(test_seed=1500000, n_episodes=200, panel="debug")
            cfg["paths"]["results"] = relative(BATCH / key)
            row = dict(key=key, exp=exp, seed=seed, config=cfg, source=src,
                       mode="test" if exp in HISTORICAL else "quick")
            if exp in HISTORICAL:
                old = RUNS / HISTORICAL[exp]
                path = old / "checkpoints" / f"seedcmp_seed{seed}.pth"
                require(seed in [v["seed"] for v in read(old / "seedcmp_summary.json")["per_seed"]],
                        f"Unknown historical seed for {key}")
                row.update(checkpoint=relative(path), sha256=digest(path),
                           original_config=relative(old / "config_snapshot.json"))
            if (exp, seed) in REUSE:
                row["reuse"] = relative(RUNS / REUSE[exp, seed])
            plan.append(row)
    return plan


def validate(row, run, initial):
    cfg = read(run / "config_snapshot.json")
    expected = row["config"]
    for field in ("seed", "training", "evaluation", "device", "env_id"):
        require(cfg[field] == expected[field], f"Configuration mismatch: {field}")
    require(read(run / "runtime.json")["python_source_sha256"] == row["source"], "Source changed")
    t = read(run / "test_summary.json")
    weight = ROOT / t["checkpoint"]
    expected_weight = (ROOT / row["checkpoint"] if row["mode"] == "test"
                       else run / "checkpoints" / cfg["paths"]["model_filename"])
    require(weight == expected_weight and digest(weight) == t["checkpoint_sha256"]
            and row.get("sha256", t["checkpoint_sha256"]) == t["checkpoint_sha256"], "Weight mismatch")
    episodes = t["episodes"]
    require(t["panel"] == "debug" and t["count"] == len(episodes) == 200 and t["epsilon"] == 0
            and t["device"].startswith("cuda") and t["env_id"] == cfg["env_id"], "Wrong evaluation")
    scores = np.array([e["return"] for e in episodes])
    require(np.array_equal([e["reset_seed"] for e in episodes], SCENES), "Scene order mismatch")
    require(np.allclose([scores.mean(), scores.std()], [t["stats"]["mean"], t["stats"]["std"]]),
            "Inconsistent statistics")
    with np.load(run / "trajectories.npz", allow_pickle=False) as archive:
        trace = dict(archive)
    require(all(np.isfinite(v).all() for v in trace.values()), "Non-finite trajectory")
    require(np.array_equal(trace["reset_seeds"], SCENES) and
            np.array_equal(trace["initial_states"], initial), "Initial conditions changed")
    offsets = trace["offsets"]
    require(offsets[0] == 0 and offsets[-1] == t["total_steps"] and
            np.array_equal(np.diff(offsets), [e["steps"] for e in episodes]), "Invalid episode lengths")
    for name in ("actions", "next_states", "rewards", "cumulative_returns"):
        require(len(trace[name]) == offsets[-1], f"Invalid trace length for {name}")
    require(np.allclose(np.add.reduceat(trace["rewards"], offsets[:-1]), scores, atol=1e-7)
            and np.allclose(trace["cumulative_returns"][offsets[1:]-1], scores), "Rewards disagree")
    result = dict(exp=row["exp"], seed=row["seed"], run=relative(run), checkpoint=relative(weight),
                  sha256=t["checkpoint_sha256"], mean=t["stats"]["mean"], std=t["stats"]["std"],
                  eval_seconds=t["seconds"], eval_steps=t["total_steps"], ends=t["end_reasons"],
                  below_200=int((scores < 200).sum()), reused="reuse" in row)
    if row["mode"] == "quick":
        h = read(run / "training_history.json")
        checks, finalists = h["checks"], h["finalists"]
        require(h["training_seed"] == row["seed"] and ROOT / h["checkpoint"] == weight
                and h["device"].startswith("cuda") and h["stop_episode"] == len(h["episodes"])
                and h["training_steps"] == sum(x["steps"] for x in h["episodes"]), "Training mismatch")
        require(h["validation_seeds"] == list(range(10000001, 10000009)) and
                h["selection_seeds"] == list(range(11000001, 11000031)), "Wrong validation panels")
        require(all(math.isfinite(x["return"]) and x["reset_seed"] == row["seed"]+i
                    for i, x in enumerate(h["episodes"], 1)), "Invalid training history")
        require([x["episode"] for x in checks] == list(range(20, h["stop_episode"]+1, 20))
                and all(len(x["scores"]) == n and math.isclose(np.mean(x["scores"]), x["mean"])
                        for group, n in ((checks, 8), (finalists, 30)) for x in group), "Validation mismatch")
        top = sorted(checks, key=lambda x: -x["mean"])[:3]
        require([v["episode"] for v in top] == [v["episode"] for v in finalists] and
                h["selected_episode"] == max(finalists, key=lambda x: x["mean"])["episode"],
                "Selection mismatch")
        require((h["stop_reason"] == "patience" and checks[-1]["stale_checks"] == 6) or
                (h["stop_reason"] == "budget" and h["stop_episode"] == 1000), "Unexpected stop")
        require(math.isclose(read(run / "quick_summary.json")["test"]["mean"], scores.mean()),
                "Quick summary mismatch")
        result.update(train_seconds=h["seconds"], train_steps=h["training_steps"],
                      stopped=h["stop_episode"], reason=h["stop_reason"], selected=h["selected_episode"])
    return result


def resources():
    data = {"disk_free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 2)}
    if os.name == "nt":
        mem = (ctypes.c_ulonglong * 8)()
        mem[0] = 64
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            data["ram_free_gib"] = round(mem[2] / 2**30, 2)
    try:
        data["gpu_mib_used_total_util_pct"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], timeout=8, text=True,
            stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        data["gpu_check_error"] = str(exc)
    return data


def event(kind, **info):
    record = dict(time=now(), event=kind, **info)
    with (BATCH / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(record["time"], kind, info, flush=True)


def summarize(done):
    groups = {}
    for exp in ORDER:
        rows = sorted([v for v in done.values() if v["exp"] == exp], key=lambda v: v["seed"])
        if not rows:
            continue
        means = [v["mean"] for v in rows]
        groups[str(exp)] = dict(seeds=[v["seed"] for v in rows], mean_of_means=float(np.mean(means)),
                                std_of_means=float(np.std(means)),
                                complete=len(rows) == (3 if exp == 11 else 5))
    write(BATCH / "summary.json", dict(updated=now(), completed=len(done), groups=groups, results=done))


def run_one(row, folder, count):
    key = row["key"]
    folder.mkdir(exist_ok=False)
    config_path = folder / "config.yaml"
    config_path.write_text(yaml.safe_dump(row["config"], sort_keys=False), encoding="utf-8")
    log = folder / "console.log"
    args = [sys.executable, "-B", "-u", "main.py", "--config", relative(config_path),
            "--mode", row["mode"], "--seed", str(row["seed"]), "--device", "auto"]
    if row["mode"] == "test":
        require(digest(ROOT / row["checkpoint"]) == row["sha256"], "Historical checkpoint changed")
        args += ["--eval-set", "debug", "--checkpoint", row["checkpoint"]]
    started = time.monotonic()
    with log.open("xb") as stream:
        proc = subprocess.Popen(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                                env=dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg"))
    meta = dict(key=key, pid=proc.pid, started=now(), log=relative(log), args=args,
                supervisor=os.getpid(), completed=count, exit_code=None)
    write(folder / "task.json", meta)
    event("START", key=key, pid=proc.pid, log=relative(log), completed=count)
    last_size, changed = -1, started
    next_check = started + 12
    intervals = []
    warned = False
    while True:
        code = proc.poll()
        stamp = time.monotonic()
        size = log.stat().st_size
        if size != last_size:
            if last_size > 0:
                intervals.append(stamp - changed)
            last_size, changed = size, stamp
        if "run" not in meta:
            runs = list((folder / "runs").glob("*_" + row["mode"]))
            if len(runs) == 1:
                meta["run"] = relative(runs[0])
                write(folder / "task.json", meta)
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        latest = lines[-1][-230:] if lines else "starting"
        silent = round(stamp - changed)
        phase = "eval" if any("Greedy evaluation" in v for v in lines) else row["mode"]
        # Use observed log gaps. Long PER updates may legitimately take much longer.
        limit = max(180 if phase != "quick" else 300,
                    4 * max(intervals[-6:], default=0))
        suspicious = any(BAD_NUMBER.search(v) or "out of memory" in v.lower() for v in lines)
        alert = suspicious or silent >= limit
        if code is not None or stamp >= next_check or (alert and not warned):
            snapshot = dict(**{**meta, "exit_code": code}, checked=now(), seconds=round(stamp-started, 1),
                            phase=phase, latest=latest, silent_seconds=silent, **resources())
            write(BATCH / "status.json", snapshot)
            event("ALERT" if alert else "CHECK", key=key, pid=proc.pid, phase=phase,
                  latest=latest, silent=silent, seconds=snapshot["seconds"], code=code,
                  gpu=snapshot.get("gpu_mib_used_total_util_pct"), ram=snapshot.get("ram_free_gib"),
                  disk=snapshot["disk_free_gib"])
            next_check = stamp + (30 if alert else 120)
            warned = alert
        if code is not None:
            meta.update(exit_code=code, finished=now(), wall_seconds=round(stamp-started, 2))
            write(folder / "task.json", meta)
            require(code == 0 and not suspicious, f"Check {log}: exit {code}, numerical warning {suspicious}")
            require("run" in meta, f"Missing run directory for {key}")
            return ROOT / meta["run"]
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--all", action="store_true")
    args = parser.parse_args()
    plan = make_plan()
    with np.load(RUNS / REUSE[4, 42] / "trajectories.npz", allow_pickle=False) as trace:
        initial = trace["initial_states"]
    done = {r["key"]: validate(r, ROOT / r["reuse"], initial) for r in plan if "reuse" in r}
    require(len(plan) == 53 and len(done) == 2, "Unexpected cohort size")
    print("Verified 28 historical weights and 2 pilot results. Plan: 24 quick, 27 test.", flush=True)
    if args.check:
        return
    BATCH.mkdir(exist_ok=True)
    with (BATCH / "queue.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = BATCH / "manifest.json"
        if manifest.exists():
            require(read(manifest) == plan, "Plan changed. Existing results preserved.")
        else:
            write(manifest, plan)
        event("QUEUE", pid=os.getpid(), tasks=len(plan), **resources())
        for row in plan:
            folder = BATCH / row["key"]
            if folder.exists():
                meta = read(folder / "task.json")
                require(meta["exit_code"] == 0, f"Inspect unfinished attempt {folder}")
                done[row["key"]] = validate(row, ROOT / meta["run"], initial)
        summarize(done)
        for row in plan:
            key = row["key"]
            if key in done:
                continue
            require(source_hash() == row["source"], "Source changed while running")
            run = run_one(row, BATCH / key, len(done))
            result = validate(row, run, initial)
            done[key] = result
            summarize(done)
            event("VERIFIED", key=key, run=relative(run), mean=round(result["mean"], 3),
                  selected=result.get("selected"), completed=len(done))
        write(BATCH / "status.json", dict(finished=now(), completed=len(done), phase="complete"))
        event("COMPLETE", completed=len(done))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if BATCH.is_dir():
            event("FAILED", pid=os.getpid(), error=repr(exc))
        raise
