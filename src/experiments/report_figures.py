"""Figures required for the course report (training / test / hyperparameter)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..plots.curves import moving_average
from ..plots.io import save_figure
from ..plots.style import apply_matplotlib_style


def plot_training_rewards(scores: list[float], out_path: str | Path, *, title: str = "Training Rewards") -> Path:
    apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(scores, alpha=0.5, color="steelblue", label="Episode Score")

    window = 100
    x_ma, ma = moving_average(scores, window)
    if len(ma) > 0:
        ax.plot(x_ma, ma, color="orange", linewidth=2, label=f"Moving Avg ({window})")

    ax.axhline(200, color="red", linestyle="--", label="Solved (200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return save_figure(out_path)


def plot_test_rewards(scores: list[float], out_path: str | Path) -> Path:
    apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(1, len(scores) + 1), scores, color="steelblue", alpha=0.7)
    mean = float(np.mean(scores))
    ax.axhline(mean, color="orange", linewidth=2, label=f"Mean: {mean:.2f}")
    ax.axhline(200, color="red", linestyle="--", label="Solved (200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(f"Test Rewards ({len(scores)} Episodes)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    return save_figure(out_path)


def plot_hyperparameter_results(results: dict[str, list[tuple[str, list[float]]]], out_path: str | Path) -> Path:
    apply_matplotlib_style()
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes)

    for ax, (exp_name, data) in zip(axes_list, results.items(), strict=True):
        for label, series in data:
            window = 50
            x_ma, smoothed = moving_average(series, window)
            if len(smoothed) > 0:
                ax.plot(x_ma, smoothed, label=label)
            else:
                ax.plot(series, label=label)
        ax.axhline(200, color="red", linestyle="--", alpha=0.5, label="Solved")
        ax.set_title(exp_name)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Avg Reward (smoothed)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Hyperparameter Sensitivity Analysis", fontsize=14)
    return save_figure(out_path)
