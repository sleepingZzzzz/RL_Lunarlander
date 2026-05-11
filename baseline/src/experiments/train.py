"""Training loop for Double DQN on Lunar Lander."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env


def _run_greedy_episode(agent: DQNAgent, env: gym.Env, *, reset_seed: int, max_t: int) -> float:
    """One episode with epsilon forced to 0 (greedy actions), then restore epsilon."""
    old_eps = float(agent.epsilon)
    agent.epsilon = 0.0
    try:
        state, _ = env.reset(seed=int(reset_seed))
        total_reward = 0.0
        for _ in range(int(max_t)):
            action = agent.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
    finally:
        agent.epsilon = old_eps
    return total_reward


def build_agent_hyperparams(cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    t = cfg["training"]
    hp: dict[str, Any] = {
        "lr": float(t["lr"]),
        "gamma": float(t["gamma"]),
        "batch_size": int(t["batch_size"]),
        "buffer_size": int(t["buffer_size"]),
        "tau": float(t["tau"]),
        "eps_start": float(t["eps_start"]),
        "eps_end": float(t["eps_end"]),
        "eps_decay": float(t["eps_decay"]),
        "update_every": int(t["update_every"]),
        "n_episodes": int(t["n_episodes"]),
        "max_t": int(t["max_t"]),
        "seed": int(cfg["seed"]),
        "device": cfg.get("device", "cuda:0"),
    }
    if overrides:
        hp.update(overrides)
    return hp


def run_training(
    cfg: dict[str, Any],
    *,
    save_path: Path | str | None = None,
    hp_overrides: dict[str, Any] | None = None,
    quiet: bool = False,
) -> tuple[DQNAgent, list[float]]:
    """
    Train until ``n_episodes`` or early stop when a 100-episode moving average crosses 200.

    ``training.early_stop_metric``:
    - ``explore``: mean of last 100 **training** episode returns (ε-greedy). Faster; not aligned with final greedy test.
    - ``greedy``: after each training episode, run one greedy episode; mean of last 100 greedy returns. Aligns with test.

    Returns ``(agent, episode_scores)`` where scores are exploratory training totals per episode.
    """
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)

    hp = build_agent_hyperparams(cfg, hp_overrides)
    agent = DQNAgent(state_size, action_size, hp)

    scores: list[float] = []
    explore_window: deque[float] = deque(maxlen=100)
    greedy_scores_window: deque[float] = deque(maxlen=100)

    early_stop_metric = str(cfg.get("training", {}).get("early_stop_metric", "greedy")).strip().lower()
    if early_stop_metric not in ("explore", "greedy"):
        raise ValueError("training.early_stop_metric must be 'explore' or 'greedy'")

    out_path = Path(save_path) if save_path is not None else Path(cfg["paths"]["checkpoints"]) / str(cfg["paths"]["model_filename"])

    if not quiet:
        print(
            f"训练开始 | env={env_id} | 设备: {agent.device} | early_stop_metric={early_stop_metric} | 超参数: {hp}"
        )
        print("-" * 60)

    greedy_seed_base = 10_000_000 + int(hp["seed"]) * 1000

    post_solve_buffer = int(cfg.get("training", {}).get("post_solve_buffer", 200))
    save_mode = str(cfg.get("training", {}).get("save_mode", "best")).strip().lower()
    if save_mode not in ("solve", "best"):
        raise ValueError(f"training.save_mode must be 'solve' or 'best', got {save_mode!r}")
    solved_at: int | None = None
    planned_stop_at: int | None = None

    best_avg = float("-inf")
    best_state_dict: dict[str, Any] | None = None

    max_episodes = int(hp["n_episodes"])
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset(seed=int(hp["seed"]) + episode)
        total_reward = 0.0

        for _ in range(int(hp["max_t"])):
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            agent.step(state, action, reward, next_state, done)
            state = next_state
            total_reward += float(reward)
            if done:
                break

        agent.decay_epsilon()
        scores.append(total_reward)
        explore_window.append(total_reward)

        if early_stop_metric == "greedy":
            greedy_r = _run_greedy_episode(
                agent,
                env,
                reset_seed=greedy_seed_base + episode,
                max_t=int(hp["max_t"]),
            )
            greedy_scores_window.append(greedy_r)
            monitor_avg = (
                float(np.mean(greedy_scores_window)) if len(greedy_scores_window) >= 100 else float("-inf")
            )
            monitor_len = len(greedy_scores_window)
            greedy_r_disp = greedy_r
        else:
            greedy_r_disp = float("nan")
            monitor_avg = (
                float(np.mean(explore_window)) if len(explore_window) >= 100 else float("-inf")
            )
            monitor_len = len(explore_window)

        if save_mode == "best" and monitor_len >= 100 and monitor_avg > best_avg:
            best_avg = monitor_avg
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in agent.qnetwork_local.state_dict().items()
            }

        disp_m = monitor_avg if monitor_len >= 100 else float("nan")
        metric_name = "GreedyAvg(100)" if early_stop_metric == "greedy" else "TrainAvg(100)"

        if not quiet:
            if early_stop_metric == "greedy":
                print(
                    f"\rEpisode {episode:4d} | Train: {total_reward:8.2f} | "
                    f"GreedyEval: {greedy_r_disp:8.2f} | {metric_name}: {disp_m:8.2f} | ε: {agent.epsilon:.3f}",
                    end="",
                )
            else:
                print(
                    f"\rEpisode {episode:4d} | Train: {total_reward:8.2f} | "
                    f"{metric_name}: {disp_m:8.2f} | ε: {agent.epsilon:.3f}",
                    end="",
                )
            if episode % 100 == 0:
                print()

        if (
            solved_at is None
            and monitor_len >= 100
            and monitor_avg >= 200.0
            and episode >= 100
        ):
            solved_at = episode
            planned_stop_at = min(max_episodes, solved_at + post_solve_buffer)
            if not quiet:
                tag = "（与贪心测试对齐）" if early_stop_metric == "greedy" else "（带探索训练回报）"
                print(f"\n✓ 问题已解决！Episode {episode}，{metric_name}={monitor_avg:.2f}{tag}")
                if planned_stop_at > episode:
                    print(f"→ 继续训练 {planned_stop_at - episode} 个 episode，用于挑选更优 best checkpoint")

        if planned_stop_at is not None and episode >= planned_stop_at:
            if not quiet:
                if save_mode == "best":
                    extra = f"best {metric_name}={best_avg:.2f}"
                else:
                    extra = "save_mode=solve"
                print(f"\n⏹ 达到 post_solve_buffer 终止点：Episode {episode}（{extra}）")
            break

    env.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if save_mode == "best" and best_state_dict is not None:
        agent.qnetwork_local.load_state_dict(best_state_dict)
        agent.qnetwork_target.load_state_dict(best_state_dict)
    agent.save(str(out_path))
    return agent, scores
