"""Training loop for Double DQN on Lunar Lander."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env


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
    Train until ``n_episodes`` or early stop when last-100 mean reward >= 200 (after ep 100).

    Returns ``(agent, episode_scores)``.
    """
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)

    hp = build_agent_hyperparams(cfg, hp_overrides)
    agent = DQNAgent(state_size, action_size, hp)

    scores: list[float] = []
    scores_window: deque[float] = deque(maxlen=100)

    out_path = Path(save_path) if save_path is not None else Path(cfg["paths"]["checkpoints"]) / str(cfg["paths"]["model_filename"])

    if not quiet:
        print(f"训练开始 | env={env_id} | 设备: {agent.device} | 超参数: {hp}")
        print("-" * 60)

    # Stop strategy:
    # - Train until n_episodes, unless the 100-episode running average first crosses 200.
    # - After first crossing, continue for `post_solve_buffer` more episodes.
    # - Save checkpoint either at stop ("solve") or by best Avg(100) ("best").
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
        scores_window.append(total_reward)
        avg = float(np.mean(scores_window)) if scores_window else 0.0

        if save_mode == "best" and avg > best_avg and episode >= 100:
            best_avg = avg
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in agent.qnetwork_local.state_dict().items()
            }

        if not quiet:
            print(
                f"\rEpisode {episode:4d} | Score: {total_reward:8.2f} | "
                f"Avg(100): {avg:8.2f} | ε: {agent.epsilon:.3f}",
                end="",
            )
            if episode % 100 == 0:
                print()

        if solved_at is None and avg >= 200.0 and episode >= 100:
            solved_at = episode
            planned_stop_at = min(max_episodes, solved_at + post_solve_buffer)
            if not quiet:
                print(f"\n✓ 问题已解决！Episode {episode}，最近100局平均分 {avg:.2f}")
                if planned_stop_at > episode:
                    print(f"→ 继续训练 {planned_stop_at - episode} 个 episode，用于挑选更优 best checkpoint")

        if planned_stop_at is not None and episode >= planned_stop_at:
            if not quiet:
                if save_mode == "best":
                    extra = f"best Avg(100)={best_avg:.2f}"
                else:
                    extra = "save_mode=solve"
                print(f"\n⏹ 达到 post_solve_buffer 终止点：Episode {episode}（{extra}）")
            break

    env.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save policy according to save_mode.
    if save_mode == "best" and best_state_dict is not None:
        agent.qnetwork_local.load_state_dict(best_state_dict)
        agent.qnetwork_target.load_state_dict(best_state_dict)
    agent.save(str(out_path))
    return agent, scores
