"""
Entry point for the refactored Lunar Lander DQN project.

Run from the project root, e.g.:

    python main.py --mode full
    python main.py --sweep
    python main.py --mode train --episodes 800
    python main.py --mode test --eval-set historical --checkpoint <saved_weights.pth> --replay
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from src.experiments.evaluate import evaluate_panel, load_agent_for_eval, read_evaluation, run_evaluation
from src.experiments.hyperparam import run_hyperparameter_sweep
from src.experiments.report_figures import (
    plot_hyperparameter_results,
    plot_test_rewards,
    plot_training_rewards,
)
from src.experiments.train import run_training
from src.utils.paths import project_path, project_relpath

ROOT = Path(__file__).resolve().parent


def _configure_stdio() -> None:
    """
    Keep stdout/stderr live when redirected to log files.

    This avoids the appearance of a "stuck" run during long sweeps launched via
    Start-Process / shell redirection on Windows.
    """
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True, write_through=True)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return data


def resolve_cfg_paths(cfg: dict, root: Path) -> dict:
    cfg = deepcopy(cfg)
    return cfg


def merge_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = deepcopy(cfg)
    t = dict(cfg["training"])
    if args.episodes is not None:
        t["n_episodes"] = int(args.episodes)
    if args.lr is not None:
        t["lr"] = float(args.lr)
    if args.gamma is not None:
        t["gamma"] = float(args.gamma)
    if args.batch_size is not None:
        t["batch_size"] = int(args.batch_size)
    cfg["training"] = t

    if args.env_id is not None:
        cfg["env_id"] = str(args.env_id)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.device is not None:
        cfg["device"] = str(args.device)

    vis = dict(cfg.get("visualization", {}) or {})
    if args.vis_episodes is not None:
        vis["n_episodes"] = int(args.vis_episodes)
    if args.render_mode is not None:
        vis["render_mode"] = str(args.render_mode)
    if args.baseline:
        t.update(loss="mse", grad_clip_norm=0.0, dueling=False, prioritized_replay=False, use_n_step=False)
    ev = cfg["evaluation"]
    if args.eval_set:
        if args.eval_set not in ev.get("panels", {}):
            raise ValueError(f"Missing evaluation panel: {args.eval_set}")
        ev.update(ev["panels"][args.eval_set], panel=args.eval_set)
    elif "panels" in ev:
        ev["panel"] = next((name for name, panel in ev["panels"].items()
                            if all(ev.get(k) == v for k, v in panel.items())), "custom")
    if args.mode == "test" and (args.eval_episodes is not None or args.first_seed is not None):
        ev["panel"] = "custom"
        if args.eval_episodes is not None:
            ev["n_episodes"] = args.eval_episodes
        if args.first_seed is not None:
            ev["test_seed"] = args.first_seed - 1
    if args.mode == "visualize" and args.first_seed is not None:
        vis["seed"] = args.first_seed - 1
    if vis:
        cfg["visualization"] = vis
    return cfg


def _stats(scores: list[float]) -> dict:
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std()) if arr.size else float("nan"),
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_seedcmp_summary(
    cfg: dict,
    runs: list[dict],
    *,
    seeds: list[int],
    seed_episode_budget: dict | None = None,
) -> dict:
    means = [r["test"]["mean"] for r in runs]
    summary = {
        "mode": "seedcmp",
        "config": {
            "lr": cfg["training"]["lr"],
            "gamma": cfg["training"]["gamma"],
            "batch_size": cfg["training"]["batch_size"],
        },
        "requested_seeds": [int(s) for s in seeds],
        "completed_seeds": [int(r["seed"]) for r in runs],
        "completed_count": len(runs),
        "requested_count": len(seeds),
        "is_partial": len(runs) < len(seeds),
        "per_seed": runs,
        "mean_of_means": float(np.mean(means)) if means else float("nan"),
        "std_of_means": float(np.std(means)) if means else float("nan"),
    }
    if seed_episode_budget is not None:
        summary["seed_episode_budget"] = {int(k): int(v) for k, v in seed_episode_budget.items()}
        summary["fixed_episode_budget"] = True
    return summary


def _make_run_dir(results_root: Path, mode: str) -> Path:
    """
    Create an output directory for this run.

    User can rename this folder later to label important runs.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_root / "runs" / f"{ts}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _rel(path: str | Path) -> str:
    return project_relpath(path)


def _record_runtime(folder: Path) -> None:
    import hashlib
    import platform
    import subprocess
    import torch
    import gymnasium
    import Box2D

    digest = hashlib.sha256()
    for source in [ROOT / "main.py", *sorted((ROOT / "src").rglob("*.py"))]:
        digest.update(source.relative_to(ROOT).as_posix().encode())
        digest.update(source.read_bytes())
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    _write_json(folder / "runtime.json", {
        "git_head": head, "python_source_sha256": digest.hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__, "gymnasium": gymnasium.__version__,
        "box2d": Box2D.__version__, "cuda": torch.version.cuda,
    })


def _review_run(folder: Path, args: argparse.Namespace, fps: int) -> None:
    from src.experiments.playback import review

    env_id, episodes = read_evaluation(folder)
    scenes = [[e] for e in episodes]
    if args.compare_run is not None:
        other_env, other = read_evaluation(project_path(args.compare_run))
        if other_env != env_id or [e.seed for e in episodes] != [e.seed for e in other]:
            raise ValueError("Comparison requires identical environments and reset seed lists")
        scenes = [[a, b] for a, b in zip(episodes, other, strict=True)]
    if args.mode == "replay" and args.first_seed is not None:
        scenes = [s for s in scenes if s[0].seed == args.first_seed]
        if not scenes:
            raise ValueError(f"No recorded scene with seed {args.first_seed}")
    print("R replay | L loop | Space pause | Up/Down speed | Left/Right change scene | Esc quit")
    review(env_id, scenes, fps)


def _visualize(cfg: dict, ckpt: Path, folder: Path) -> None:
    from src.experiments.playback import export_video, review

    vis = cfg["visualization"]
    agent = load_agent_for_eval(cfg, ckpt)
    episodes = evaluate_panel(agent, cfg, int(vis["seed"]) + 1, int(vis["n_episodes"]))
    scenes = [[e] for e in episodes]
    scores = [e.score for e in episodes]
    summary = {
        "mode": "visualize", "checkpoint": _rel(ckpt), "episodes": len(episodes),
        "scores": scores, "stats": _stats(scores), "reset_seeds": [e.seed for e in episodes],
    }
    fps = int(vis.get("video_fps", 30))
    if vis.get("save_video", True):
        path = folder / "results" / vis.get("video_filename", "visualization_rollout.mp4")
        export_video(cfg["env_id"], scenes, path, fps, int(vis.get("episode_pause_frames", 12)))
        summary["video_path"] = _rel(path)
    _write_json(folder / "visualize_summary.json", summary)
    if vis.get("render_mode", "human") == "human":
        review(cfg["env_id"], scenes, fps)


def _train(cfg: dict, ckpt: Path, folder: Path):
    return run_training(cfg, save_path=ckpt, history_path=folder / "training_history.json")


def _test(cfg: dict, ckpt: Path, folder: Path):
    # Always evaluate the saved policy, including after training in the same process.
    agent = load_agent_for_eval(cfg, ckpt)
    return run_evaluation(agent, cfg, folder=folder, checkpoint=ckpt)


def main() -> None:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="DQN Lunar Lander (refactored)")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--mode",
        choices=["quick", "structcmp", "seedcmp", "train", "test", "visualize", "replay", "sweep", "full"],
        default="full",
        help=(
            "quick: 1 seed + 1 config (train+test, fast iteration); "
            "structcmp: 1 seed + 3 hyperparameter configs; "
            "seedcmp: 5 seeds + same config (compare config changes); "
            "visualize: short rendered greedy rollout; replay: inspect recorded trajectories; "
            "train/test/sweep/full are legacy pipeline modes"
        ),
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Shortcut for --mode sweep: run the shared-default 7-run sweep and save hyperparameter_results.png",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Weights for test mode (default: checkpoints/<model_filename> from config)",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override training.n_episodes")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr")
    parser.add_argument("--gamma", type=float, default=None, help="Override training.gamma")
    parser.add_argument("--batch_size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--env_id", type=str, default=None, help="Override env_id (e.g. LunarLander-v3)")
    parser.add_argument("--seed", type=int, default=None, help="Override global seed")
    parser.add_argument("--vis_episodes", type=int, default=None, help="Override visualization.n_episodes")
    parser.add_argument(
        "--render_mode",
        type=str,
        default=None,
        help="Override visualization.render_mode (e.g. human, rgb_array)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device: auto | cpu | cuda | cuda:N | N (e.g. 0 for GPU 0)",
    )
    parser.add_argument("--no_hyperexp", action="store_true", help="Skip hyperparameter sweep in full mode")
    parser.add_argument("--baseline", action="store_true", help="Use the earlier MSE, unclipped, one-step Double DQN settings")
    parser.add_argument("--eval-set", choices=["historical", "debug", "holdout"], help="Fixed test panel (default: debug)")
    parser.add_argument("--eval-episodes", type=int, help="Override number of test episodes")
    parser.add_argument("--first-seed", type=int, help="Actual first reset seed, or scene to replay")
    parser.add_argument("--replay", action="store_true", help="Review saved scenes after test mode finishes")
    parser.add_argument("--run", type=Path, help="Run folder containing test_summary.json for replay mode")
    parser.add_argument("--compare-run", type=Path, help="Second recorded run, shown on the right in replay mode")
    args = parser.parse_args()
    if args.sweep:
        if args.mode not in ("full", "sweep"):
            parser.error("--sweep cannot be combined with --mode values other than 'sweep'")
        args.mode = "sweep"

    if args.replay and args.mode != "test":
        parser.error("--replay requires --mode test")
    if args.mode == "replay" and args.run is None:
        parser.error("--mode replay requires --run")
    if args.mode != "replay" and (args.run or args.compare_run):
        parser.error("--run and --compare-run require --mode replay")
    if args.first_seed is not None and (args.first_seed < 0 or args.mode not in ("test", "visualize", "replay")):
        parser.error("--first-seed requires test, visualize or replay mode and a nonnegative seed")
    if args.eval_episodes is not None and (args.mode != "test" or args.eval_episodes < 1):
        parser.error("--eval-episodes requires test mode and a positive count")
    if args.eval_set and args.mode != "test":
        parser.error("--eval-set requires test mode. Training uses the debug panel.")
    if args.eval_set == "holdout" and (args.eval_episodes is not None or args.first_seed is not None):
        parser.error("The holdout panel is fixed")
    cfg = resolve_cfg_paths(load_config(args.config), ROOT)
    cfg = merge_cli_overrides(cfg, args)

    if args.mode == "replay":
        _review_run(project_path(args.run), args, int(cfg["visualization"]["video_fps"]))
        return
    if args.mode in ("test", "visualize"):
        default = Path(cfg["paths"]["checkpoints"]) / cfg["paths"]["model_filename"]
        if not project_path(args.checkpoint or default).is_file():
            parser.error(f"Checkpoint not found: {args.checkpoint or default}")

    results_root = project_path(cfg["paths"]["results"])
    ckpt_root = project_path(cfg["paths"]["checkpoints"])
    results_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Per-run output directory; user can rename later.
    run_dir = _make_run_dir(results_root, args.mode)
    run_ckpt_dir = run_dir / "checkpoints"
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_results_dir = run_dir / "results"
    run_results_dir.mkdir(parents=True, exist_ok=True)
    # Snapshot config used for this run (for reproducibility).
    _write_json(run_dir / "config_snapshot.json", cfg)
    _record_runtime(run_dir)

    default_ckpt = ckpt_root / str(cfg["paths"]["model_filename"])
    # For modes that TRAIN, write checkpoints into the run folder.
    if args.mode in ("quick", "structcmp", "seedcmp", "train", "sweep", "full"):
        ckpt_dir = run_ckpt_dir
        ckpt_path = ckpt_dir / str(cfg["paths"]["model_filename"])
        if args.checkpoint is not None:
            # Allow explicit override even in training modes.
            ckpt_path = project_path(args.checkpoint)
    else:
        ckpt_dir = ckpt_root
        ckpt_path = project_path(args.checkpoint) if args.checkpoint is not None else default_ckpt

    train_scores: list[float] | None = None

    if args.mode == "quick":
        # Equivalent to: train + test, but explicitly skips sweep.
        print("=" * 60)
        print("快速迭代：1 seed + 1 config（训练 + 测试，不跑超参实验）")
        print("=" * 60)
        _, train_scores = _train(cfg, ckpt_path, run_dir)
        plot_training_rewards(train_scores, run_results_dir / "training_rewards.png")
        test_scores = _test(cfg, ckpt_path, run_dir)
        plot_test_rewards(test_scores, run_results_dir / "test_rewards.png")
        summary = {"mode": "quick", "train": {"episodes": len(train_scores)}, "test": _stats(test_scores)}
        _write_json(run_dir / "quick_summary.json", summary)
        print("\n全部完成！结果已保存至:", _rel(run_dir))
        return

    if args.mode == "structcmp":
        print("=" * 60)
        print("结构对比：1 seed + 3 configs（训练 + 测试）")
        print("=" * 60)
        comp = cfg.get("comparisons", {}) or {}
        configs = comp.get("struct_configs") or []
        if not configs:
            raise ValueError("comparisons.struct_configs is missing in config.yaml")

        # Optional override for faster comparisons
        n_ep_override = comp.get("n_episodes", None)

        runs = []
        base_seed = int(cfg["seed"])
        for item in configs:
            name = str(item["name"])
            cfg_run = deepcopy(cfg)
            cfg_run["seed"] = base_seed

            cfg_run["training"] = dict(cfg_run["training"])
            cfg_run["training"]["lr"] = float(item["lr"])
            cfg_run["training"]["gamma"] = float(item["gamma"])
            cfg_run["training"]["batch_size"] = int(item["batch_size"])
            if n_ep_override is not None:
                cfg_run["training"]["n_episodes"] = int(n_ep_override)

            ckpt = ckpt_dir / f"structcmp_{name}.pth"
            records = run_dir / ckpt.stem
            _, train_i = _train(cfg_run, ckpt, records)
            plot_training_rewards(train_i, run_results_dir / f"structcmp_{name}_training.png", title=f"Training Rewards ({name})")
            test_i = _test(cfg_run, ckpt, records)
            plot_test_rewards(test_i, run_results_dir / f"structcmp_{name}_test.png")

            runs.append(
                {
                    "name": name,
                    "config": {"lr": cfg_run["training"]["lr"], "gamma": cfg_run["training"]["gamma"], "batch_size": cfg_run["training"]["batch_size"]},
                    "train_episodes": len(train_i),
                    "test": _stats(test_i),
                    "checkpoint": _rel(ckpt),
                }
            )

        summary = {"mode": "structcmp", "seed": base_seed, "runs": runs}
        _write_json(run_dir / "structcmp_summary.json", summary)
        print("\n全部完成！结果已保存至:", _rel(run_dir))
        return

    if args.mode == "seedcmp":
        print("=" * 60)
        print("配置对比：5 seeds + 同一 config（训练 + 测试）")
        print("=" * 60)
        comp = cfg.get("comparisons", {}) or {}
        seeds = [int(s) for s in (comp.get("seeds") or [])]
        if not seeds:
            raise ValueError("comparisons.seeds is missing in config.yaml")

        n_ep_override = comp.get("n_episodes", None)
        seed_episode_budget = comp.get("seed_episode_budget")

        def _episode_cap_for_seed(budget: dict, s: int) -> int:
            if s in budget:
                return int(budget[s])
            if str(s) in budget:
                return int(budget[str(s)])
            raise KeyError(
                f"comparisons.seed_episode_budget missing entry for seed {s}; "
                f"keys={list(budget.keys())!r}"
            )

        runs = []
        for seed in seeds:
            seed_i = int(seed)
            cfg_run = deepcopy(cfg)
            cfg_run["seed"] = seed_i
            if seed_episode_budget is not None:
                if not isinstance(seed_episode_budget, dict) or not seed_episode_budget:
                    raise ValueError("comparisons.seed_episode_budget must be a non-empty mapping")
                cfg_run["training"] = dict(cfg_run["training"])
                cfg_run["training"]["n_episodes"] = _episode_cap_for_seed(seed_episode_budget, seed_i)
                cfg_run["training"]["fixed_episode_budget"] = True
            elif n_ep_override is not None:
                cfg_run["training"] = dict(cfg_run["training"])
                cfg_run["training"]["n_episodes"] = int(n_ep_override)

            ckpt = ckpt_dir / f"seedcmp_seed{seed_i}.pth"
            records = run_dir / ckpt.stem
            _, train_i = _train(cfg_run, ckpt, records)
            plot_training_rewards(train_i, run_results_dir / f"seedcmp_seed{seed_i}_training.png", title=f"Training Rewards (seed={seed_i})")
            test_i = _test(cfg_run, ckpt, records)
            plot_test_rewards(test_i, run_results_dir / f"seedcmp_seed{seed_i}_test.png")

            runs.append(
                {
                    "seed": seed_i,
                    "train_episodes": len(train_i),
                    "test": _stats(test_i),
                    "checkpoint": _rel(ckpt),
                }
            )
            _write_json(
                run_dir / "seedcmp_summary.json",
                _build_seedcmp_summary(
                    cfg,
                    runs,
                    seeds=seeds,
                    seed_episode_budget=seed_episode_budget,
                ),
            )

        _write_json(
            run_dir / "seedcmp_summary.json",
            _build_seedcmp_summary(
                cfg,
                runs,
                seeds=seeds,
                seed_episode_budget=seed_episode_budget,
            ),
        )
        print("\n全部完成！结果已保存至:", _rel(run_dir))
        return

    if args.mode == "sweep":
        print("=" * 60)
        print("超参数实验：共享 default + 单变量对比（共 7 次训练）")
        print("=" * 60)
        exp_results = run_hyperparameter_sweep(cfg, checkpoint_dir=ckpt_dir)
        plot_hyperparameter_results(exp_results, run_results_dir / "hyperparameter_results.png")
        print("\n全部完成！结果已保存至:", _rel(run_dir))
        return

    if args.mode == "visualize":
        _visualize(cfg, ckpt_path, run_dir)
        print("Results:", _rel(run_dir))
        return

    if args.mode in ("train", "full"):
        print("=" * 60)
        print("阶段 1/3: 训练 DQN Agent")
        print("=" * 60)
        _, train_scores = _train(cfg, ckpt_path, run_dir)
        assert train_scores is not None
        plot_training_rewards(train_scores, run_results_dir / "training_rewards.png")

    if args.mode in ("test", "full"):
        print("\n" + "=" * 60)
        print(f"Test panel: {cfg['evaluation'].get('panel', 'custom')} | checkpoint: {_rel(ckpt_path)}")
        test_scores = _test(cfg, ckpt_path, run_dir)
        plot_test_rewards(test_scores, run_results_dir / "test_rewards.png")

    if args.replay:
        print("Saved evaluation:", _rel(run_dir))
        _review_run(run_dir, args, int(cfg["visualization"]["video_fps"]))

    if args.mode == "full" and not args.no_hyperexp:
        print("\n" + "=" * 60)
        print("阶段 3/3: 超参数实验（见 config.yaml）")
        print("=" * 60)
        exp_results = run_hyperparameter_sweep(cfg, checkpoint_dir=ckpt_dir)
        plot_hyperparameter_results(exp_results, run_results_dir / "hyperparameter_results.png")

    print("\n全部完成！结果已保存至:", _rel(run_dir))


if __name__ == "__main__":
    main()
