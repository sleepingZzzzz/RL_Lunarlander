"""Greedy policy rollouts shared by validation, testing and playback."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import gymnasium as gym
import numpy as np

from ..core.dqn_agent import DQNAgent


@dataclass
class Episode:
    seed: int
    states: np.ndarray   # Initial observation followed by each resulting observation.
    actions: np.ndarray
    rewards: np.ndarray
    terminated: bool
    truncated: bool
    cutoff: bool
    seconds: float

    @property
    def score(self) -> float:
        return float(self.rewards.sum())

    @property
    def reason(self) -> str:
        if self.terminated:
            if self.rewards[-1] == 100:
                return "at_rest"
            if abs(self.states[-1, 0]) >= 1:
                return "out_of_bounds"
            return "body_contact" if self.rewards[-1] == -100 else "terminated"
        return "max_steps" if self.cutoff else "time_limit"

    def summary(self) -> dict:
        contacts = self.states[1:, 6:8] > 0
        contact_steps = np.flatnonzero(contacts.any(axis=1))
        first = int(contact_steps[0]) + 1 if contact_steps.size else None
        counts = np.bincount(self.actions, minlength=4)
        return {
            "reset_seed": self.seed, "return": self.score, "steps": len(self.actions),
            "terminated": self.terminated, "truncated": self.truncated,
            "local_cutoff": self.cutoff, "end_reason": self.reason,
            "action_counts": counts.tolist(), "main_engine_steps": int(counts[2]),
            "side_engine_steps": int(counts[1] + counts[3]),
            "leg_contact_steps": contacts.sum(axis=0).tolist(),
            "first_contact_step": first,
            "pre_contact_state": self.states[first - 1].tolist() if first is not None else None,
            "final_state": self.states[-1].tolist(), "seconds": self.seconds,
        }


def greedy_episode(agent: DQNAgent, env: gym.Env, seed: int, max_t: int) -> Episode:
    if max_t <= 0:
        raise ValueError("training.max_t must be positive")
    start = perf_counter()
    old_eps = agent.epsilon
    agent.epsilon = 0.0
    try:
        obs, _ = env.reset(seed=seed)
        states = [obs.copy()]
        actions, rewards = [], []
        for _ in range(max_t):
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            states.append(obs.copy())
            actions.append(action)
            rewards.append(float(reward))
            if terminated or truncated:
                break
    finally:
        agent.epsilon = old_eps
    return Episode(
        seed, np.asarray(states), np.asarray(actions, dtype=np.int64), np.asarray(rewards),
        bool(terminated), bool(truncated), not (terminated or truncated), perf_counter() - start,
    )
