"""Matplotlib backend and default style for non-interactive runs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")


def apply_matplotlib_style() -> None:
    """Set conservative defaults for paper-style figures."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "font.size": 11,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )
