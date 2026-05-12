"""Project-relative path helpers."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path_like: str | Path) -> Path:
    """Resolve a path against the project root unless it is already absolute."""
    path = Path(path_like)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relpath(path_like: str | Path) -> str:
    """Return a project-relative path string when possible."""
    path = project_path(path_like)
    try:
        rel = os.path.relpath(path, PROJECT_ROOT)
    except ValueError:
        return str(path)
    return str(Path(rel))
