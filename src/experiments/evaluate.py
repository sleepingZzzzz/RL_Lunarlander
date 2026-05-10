"""Greedy evaluation over N episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env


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


def run_evaluation(agent: DQNAgent, cfg: dict[str, Any], *, quiet: bool = False) -> list[float]:
    """Run ``evaluation.n_episodes`` greedy episodes; epsilon forced to 0."""
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    n_episodes = int(cfg["evaluation"]["n_episodes"])
    test_seed = int(cfg["evaluation"]["test_seed"])

    scores: list[float] = []
    agent.epsilon = 0.0

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=test_seed + ep)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)
        scores.append(total_reward)
        if not quiet:
            print(f"\r测试 Episode {ep:3d}/{n_episodes} | Score: {total_reward:8.2f}", end="")

    env.close()
    mean = float(np.mean(scores))
    std = float(np.std(scores))
    if not quiet:
        print(f"\n测试完成 | 平均分: {mean:.2f} ± {std:.2f}")
    return scores
