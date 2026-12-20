"""Load compatible checkpoints, evaluate fixed scenarios and save reproducible traces."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env
from ..utils.paths import project_relpath
from .rollout import Episode, greedy_episode


def load_agent_for_eval(cfg: dict[str, Any], checkpoint: Path | str) -> DQNAgent:
    """Build agent with same architecture/hyperparams as training, then load weights."""
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)
    env.close()

    from .train import build_agent_hyperparams

    hp = build_agent_hyperparams(cfg)
    agent = DQNAgent(state_size, action_size, hp)
    agent.load(str(checkpoint))
    return agent


def evaluate_panel(
    agent: DQNAgent, cfg: dict, first_seed: int, count: int, *, quiet: bool = False,
) -> list[Episode]:
    if first_seed < 0 or count <= 0:
        raise ValueError("Evaluation requires a nonnegative first seed and a positive episode count")
    episodes = []
    with closing(make_env(cfg["env_id"])) as env:
        for seed in range(first_seed, first_seed + count):
            ep = greedy_episode(agent, env, seed, int(cfg["training"]["max_t"]))
            episodes.append(ep)
            if not quiet:
                print(f"\rEpisode {len(episodes):3d}/{count} | seed {seed} | return {ep.score:8.2f}", end="")
    if not quiet:
        print()
    return episodes


def save_evaluation(
    folder: Path, cfg: dict, checkpoint: Path, episodes: list[Episode], seconds: float, device: str,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    scores = np.array([ep.score for ep in episodes])
    p10, median, p90 = np.percentile(scores, [10, 50, 90])
    summary = {
        "env_id": cfg["env_id"], "panel": cfg["evaluation"].get("panel", "custom"),
        "checkpoint": project_relpath(checkpoint),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "device": device, "epsilon": 0.0, "seconds": seconds,
        "mean_steps": float(np.mean([len(ep.actions) for ep in episodes])),
        "total_steps": sum(len(ep.actions) for ep in episodes),
        "count": len(episodes), "first_seed": episodes[0].seed, "last_seed": episodes[-1].seed,
        "stats": {
            "mean": float(scores.mean()), "std": float(scores.std()),
            "min": float(scores.min()), "max": float(scores.max()),
            "median": float(median), "p10": float(p10), "p90": float(p90),
        },
        "end_reasons": dict(Counter(ep.reason for ep in episodes)),
        "state_fields": ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"],
        "episodes": [ep.summary() for ep in episodes],
    }
    # Keep one contiguous array per field. Offsets delimit each episode's transitions.
    np.savez_compressed(
        folder / "trajectories.npz",
        offsets=np.cumsum([0] + [len(ep.actions) for ep in episodes]),
        reset_seeds=np.array([ep.seed for ep in episodes]),
        initial_states=np.stack([ep.states[0] for ep in episodes]),
        next_states=np.concatenate([ep.states[1:] for ep in episodes]),
        actions=np.concatenate([ep.actions for ep in episodes]),
        rewards=np.concatenate([ep.rewards for ep in episodes]),
        cumulative_returns=np.concatenate([ep.rewards.cumsum() for ep in episodes]),
    )
    (folder / "test_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )


def read_evaluation(folder: Path) -> tuple[str, list[Episode]]:
    summary = json.loads((folder / "test_summary.json").read_text(encoding="utf-8"))
    with np.load(folder / "trajectories.npz", allow_pickle=False) as archive:
        data = dict(archive)
    episodes = []
    for i, row in enumerate(summary["episodes"]):
        start, end = data["offsets"][i:i+2]
        states = np.vstack((data["initial_states"][i], data["next_states"][start:end]))
        ep = Episode(
            int(data["reset_seeds"][i]), states, data["actions"][start:end], data["rewards"][start:end],
            row["terminated"], row["truncated"], row["local_cutoff"], row["seconds"],
        )
        if ep.seed != row["reset_seed"] or len(ep.actions) != row["steps"] or not np.isclose(ep.score, row["return"]):
            raise ValueError(f"Trace does not match summary for episode {i + 1}")
        episodes.append(ep)
    return summary["env_id"], episodes


def run_evaluation(
    agent: DQNAgent, cfg: dict[str, Any], *, quiet: bool = False,
    folder: Path | None = None, checkpoint: Path | None = None,
) -> list[float]:
    evaluation = cfg["evaluation"]
    first = int(evaluation["test_seed"]) + 1
    count = int(evaluation["n_episodes"])
    if not quiet:
        print(f"Greedy evaluation | reset seeds {first}–{first + count - 1} | device {agent.device}")
    start = perf_counter()
    episodes = evaluate_panel(agent, cfg, first, count, quiet=quiet)
    seconds = perf_counter() - start
    if folder is not None:
        if checkpoint is None:
            raise ValueError("A checkpoint path is required when saving evaluation records")
        save_evaluation(folder, cfg, checkpoint, episodes, seconds, str(agent.device))
    scores = [ep.score for ep in episodes]
    if not quiet:
        print(f"Mean {np.mean(scores):.2f} ± {np.std(scores):.2f} | {count} episodes | {seconds:.2f} s")
    return scores
