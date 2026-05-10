"""Gymnasium Lunar Lander environment construction."""

from __future__ import annotations

import gymnasium as gym


def make_env(env_id: str, *, render_mode: str | None = None) -> gym.Env:
    """
    Create a Lunar Lander environment.

    Typical ids: ``LunarLander-v2`` (course PDF), ``LunarLander-v3`` (Gymnasium default).
    """
    return gym.make(env_id, render_mode=render_mode)
