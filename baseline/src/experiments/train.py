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

    for episode in range(1, int(hp["n_episodes"]) + 1):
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

        if not quiet:
            print(
                f"\rEpisode {episode:4d} | Score: {total_reward:8.2f} | "
                f"Avg(100): {avg:8.2f} | ε: {agent.epsilon:.3f}",
                end="",
            )
            if episode % 100 == 0:
                print()

        if avg >= 200.0 and episode >= 100:
            if not quiet:
                print(f"\n✓ 问题已解决！Episode {episode}，最近100局平均分 {avg:.2f}")
            break

    env.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(out_path))
    return agent, scores
