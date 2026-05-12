"""Training loop for Double DQN on Lunar Lander."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env
from ..utils.paths import project_path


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


def _run_greedy_eval_batch(
    agent: DQNAgent,
    env: gym.Env,
    *,
    reset_seed_base: int,
    n_episodes: int,
    max_t: int,
) -> float:
    """Evaluate the same policy on multiple greedy episodes and return the mean score."""
    scores = [
        _run_greedy_episode(agent, env, reset_seed=int(reset_seed_base) + i, max_t=max_t)
        for i in range(int(n_episodes))
    ]
    return float(np.mean(scores)) if scores else float("nan")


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
        "loss": str(t.get("loss", "mse")),
        "grad_clip_norm": float(t.get("grad_clip_norm", 0.0)),
        "dueling": bool(t.get("dueling", False)),
        "prioritized_replay": bool(t.get("prioritized_replay", False)),
        "per_alpha": float(t.get("per_alpha", 0.6)),
        "per_beta_start": float(t.get("per_beta_start", 0.4)),
        "per_beta_frames": int(t.get("per_beta_frames", 100_000)),
        "per_priority_eps": float(t.get("per_priority_eps", 1.0e-5)),
        "use_n_step": bool(t.get("use_n_step", False)),
        "n_step": int(t.get("n_step", 3)),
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
    Train until ``n_episodes`` or early stop based on a moving-average monitor and
    patience after the solved threshold is first reached.

    Unless ``training.fixed_episode_budget`` is True, in which case training always
    runs for exactly ``n_episodes`` and ignores early stop.

    ``training.early_stop_metric``:
    - ``explore``: mean of recent **training** episode returns (ε-greedy).
    - ``greedy``: every ``greedy_eval_every`` episodes, run one or more greedy episodes and
      monitor the rolling mean of those checkpoint-level greedy evaluations.

    Returns ``(agent, episode_scores)`` where scores are exploratory training totals per episode.
    """
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)

    hp = build_agent_hyperparams(cfg, hp_overrides)
    agent = DQNAgent(state_size, action_size, hp)

    scores: list[float] = []

    early_stop_metric = str(cfg.get("training", {}).get("early_stop_metric", "greedy")).strip().lower()
    if early_stop_metric not in ("explore", "greedy"):
        raise ValueError("training.early_stop_metric must be 'explore' or 'greedy'")

    monitor_window = int(cfg.get("training", {}).get("monitor_window", 20))
    if monitor_window <= 0:
        raise ValueError("training.monitor_window must be a positive integer")
    explore_window: deque[float] = deque(maxlen=monitor_window)
    greedy_scores_window: deque[float] = deque(maxlen=monitor_window)
    greedy_eval_upgrade_window = int(cfg.get("training", {}).get("greedy_eval_upgrade_window", 20))
    if greedy_eval_upgrade_window <= 0:
        raise ValueError("training.greedy_eval_upgrade_window must be a positive integer")
    greedy_upgrade_scores_window: deque[float] = deque(maxlen=greedy_eval_upgrade_window)

    solved_threshold = float(cfg.get("training", {}).get("early_stop_threshold", 200.0))
    patience = int(cfg.get("training", {}).get("early_stop_patience", 40))
    if patience <= 0:
        raise ValueError("training.early_stop_patience must be a positive integer")
    min_delta = float(cfg.get("training", {}).get("early_stop_min_delta", 3.0))
    if min_delta < 0.0:
        raise ValueError("training.early_stop_min_delta must be >= 0")
    greedy_eval_every = int(cfg.get("training", {}).get("greedy_eval_every", 10))
    if greedy_eval_every <= 0:
        raise ValueError("training.greedy_eval_every must be a positive integer")
    greedy_eval_episodes_early = int(cfg.get("training", {}).get("greedy_eval_episodes_early", 1))
    greedy_eval_episodes_late = int(cfg.get("training", {}).get("greedy_eval_episodes_late", 3))
    if greedy_eval_episodes_early <= 0 or greedy_eval_episodes_late <= 0:
        raise ValueError("training.greedy_eval_episodes_early/late must be positive integers")
    greedy_eval_upgrade_threshold = float(cfg.get("training", {}).get("greedy_eval_upgrade_threshold", 150.0))

    out_path = (
        project_path(save_path)
        if save_path is not None
        else project_path(Path(cfg["paths"]["checkpoints"]) / str(cfg["paths"]["model_filename"]))
    )

    if not quiet:
        print(
            f"训练开始 | env={env_id} | 设备: {agent.device} | early_stop_metric={early_stop_metric} | 超参数: {hp}"
        )
        print("-" * 60)

    # Greedy-eval seed offsets training resets (`seed + episode`) to avoid collisions.
    greedy_seed_base = 10_000_000 + int(hp["seed"]) * 1000

    # Stop strategy:
    # - Save checkpoint either at stop ("solve") or by best monitor average ("best").
    # - Once monitor Avg(window) reaches the solved threshold, switch into patience mode.
    # - Stop when the monitor has not improved by `min_delta` for `patience` episodes.
    # - If ``fixed_episode_budget`` is True, always run exactly ``n_episodes``.
    fixed_episode_budget = bool(cfg.get("training", {}).get("fixed_episode_budget", False))
    save_mode = str(cfg.get("training", {}).get("save_mode", "best")).strip().lower()
    if save_mode not in ("solve", "best"):
        raise ValueError(f"training.save_mode must be 'solve' or 'best', got {save_mode!r}")

    best_avg = float("-inf")
    best_avg_episode: int | None = None
    best_state_dict: dict[str, Any] | None = None
    threshold_reached = False
    threshold_episode: int | None = None
    last_meaningful_improve_episode: int | None = None
    patience_best = float("-inf")
    last_monitor_avg = float("-inf")
    last_monitor_len = 0
    last_upgrade_avg = float("-inf")
    last_upgrade_len = 0
    current_greedy_eval_episodes = greedy_eval_episodes_early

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

        did_monitor_update = False
        if early_stop_metric == "greedy":
            if (
                last_upgrade_len >= greedy_eval_upgrade_window
                and last_upgrade_avg >= greedy_eval_upgrade_threshold
            ):
                current_greedy_eval_episodes = greedy_eval_episodes_late
            else:
                current_greedy_eval_episodes = greedy_eval_episodes_early

            if episode % greedy_eval_every == 0:
                greedy_r = _run_greedy_eval_batch(
                    agent,
                    env,
                    reset_seed_base=greedy_seed_base + episode * 100,
                    n_episodes=current_greedy_eval_episodes,
                    max_t=int(hp["max_t"]),
                )
                greedy_scores_window.append(greedy_r)
                greedy_upgrade_scores_window.append(greedy_r)
                monitor_avg = (
                    float(np.mean(greedy_scores_window))
                    if len(greedy_scores_window) >= monitor_window
                    else float("-inf")
                )
                monitor_len = len(greedy_scores_window)
                upgrade_avg = (
                    float(np.mean(greedy_upgrade_scores_window))
                    if len(greedy_upgrade_scores_window) >= greedy_eval_upgrade_window
                    else float("-inf")
                )
                upgrade_len = len(greedy_upgrade_scores_window)
                last_monitor_avg = monitor_avg
                last_monitor_len = monitor_len
                last_upgrade_avg = upgrade_avg
                last_upgrade_len = upgrade_len
                greedy_r_disp = greedy_r
                did_monitor_update = True
            else:
                greedy_r_disp = float("nan")
                monitor_avg = last_monitor_avg
                monitor_len = last_monitor_len
        else:
            current_greedy_eval_episodes = 0
            greedy_r_disp = float("nan")
            monitor_avg = (
                float(np.mean(explore_window)) if len(explore_window) >= monitor_window else float("-inf")
            )
            monitor_len = len(explore_window)
            last_monitor_avg = monitor_avg
            last_monitor_len = monitor_len
            did_monitor_update = True

        if (
            save_mode == "best"
            and did_monitor_update
            and monitor_len >= monitor_window
            and monitor_avg > best_avg
        ):
            best_avg = monitor_avg
            best_avg_episode = episode
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in agent.qnetwork_local.state_dict().items()
            }

        disp_m = monitor_avg if monitor_len >= monitor_window else float("nan")
        metric_name = f"GreedyAvg({monitor_window})" if early_stop_metric == "greedy" else f"TrainAvg({monitor_window})"

        if not quiet:
            if early_stop_metric == "greedy":
                print(
                    f"\rEpisode {episode:4d} | Train: {total_reward:8.2f} | "
                    f"GreedyEvalMean({current_greedy_eval_episodes}): {greedy_r_disp:8.2f} | "
                    f"{metric_name}: {disp_m:8.2f} | ε: {agent.epsilon:.3f}",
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
            did_monitor_update
            and monitor_len >= monitor_window
            and episode >= monitor_window
            and monitor_avg >= solved_threshold
        ):
            if not threshold_reached:
                threshold_reached = True
                threshold_episode = episode
                patience_best = monitor_avg
                last_meaningful_improve_episode = episode
                if not quiet:
                    tag = "（与贪心测试对齐）" if early_stop_metric == "greedy" else "（带探索训练回报）"
                    print(f"\n✓ 达到 solved 阈值！Episode {episode}，{metric_name}={monitor_avg:.2f}{tag}")
                    print(
                        f"→ 进入 patience 观察期：若连续 {patience} 个 episode 未提升超过 {min_delta:.2f}，则停止训练"
                    )
            elif monitor_avg > patience_best + min_delta:
                patience_best = monitor_avg
                last_meaningful_improve_episode = episode

        if threshold_reached and last_meaningful_improve_episode is not None:
            stale_episodes = episode - last_meaningful_improve_episode
        else:
            stale_episodes = 0

        if (
            monitor_len >= monitor_window
            and did_monitor_update
            and not fixed_episode_budget
            and threshold_reached
            and last_meaningful_improve_episode is not None
            and stale_episodes >= patience
        ):
            if not quiet:
                if save_mode == "best":
                    extra = f"best {metric_name}={best_avg:.2f}"
                    if best_avg_episode is not None:
                        extra += f" @ episode {best_avg_episode}"
                else:
                    extra = "save_mode=solve"
                print(
                    f"\n⏹ 触发 patience early stop：Episode {episode} "
                    f"（threshold @ {threshold_episode}, stale={stale_episodes}, {extra}）"
                )
            break

    env.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save policy according to save_mode.
    if save_mode == "best" and best_state_dict is not None:
        agent.qnetwork_local.load_state_dict(best_state_dict)
        agent.qnetwork_target.load_state_dict(best_state_dict)
    agent.save(str(out_path))
    return agent, scores
