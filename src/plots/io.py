"""Figure save helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_figure(path: str | Path, *, tight_layout: bool = True) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out
