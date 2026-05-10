"""Time-series smoothing helpers."""

from __future__ import annotations

import numpy as np


def moving_average(values: list[float] | np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (x_indices, smoothed_values) for a trailing moving average.

    x aligns with the last index of each window (same convention as np.convolve mode='valid').
    """
    arr = np.asarray(values, dtype=np.float64)
    if window <= 0:
        raise ValueError("window must be positive")
    if len(arr) < window:
        return np.array([], dtype=int), np.array([], dtype=np.float64)

    smoothed = np.convolve(arr, np.ones(window, dtype=np.float64) / window, mode="valid")
    x = np.arange(window - 1, len(arr), dtype=int)
    return x, smoothed
