"""Hyperparameter sensitivity sweeps (assignment requirement)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .train import run_training
from ..utils.paths import project_path


def _safe_label_for_filename(label: str) -> str:
    s = re.sub(r"[^\w.\-]+", "_", label.strip())
    return s.strip("_") or "run"


def _default_index_from_second_largest(values: list[Any]) -> int:
    """
    Pick the shared default as the second-largest numeric value in a 3-value sweep.

    This matches the course-report figure style where all three subplots reuse the
    same baseline/default curve, rather than retraining that default once per block.
    """
    numeric_values = [float(v) for v in values]
    unique_values = sorted(set(numeric_values))
    if len(unique_values) < 3:
        raise ValueError("Each hyperparameter sweep block must contain at least 3 distinct numeric values")
    default_value = unique_values[-2]
    for idx, value in enumerate(numeric_values):
        if value == default_value:
            return idx
    raise ValueError(f"Could not infer default index from values={values!r}")


def _run_single_sweep_training(
    cfg: dict[str, Any],
    *,
    checkpoint_dir: Path,
    hp_overrides: dict[str, Any],
    checkpoint_name: str,
) -> list[float]:
    tmp_path = checkpoint_dir / checkpoint_name
    cfg_train = dict(cfg)
    cfg_train["training"] = dict(cfg["training"])
    cfg_train["training"]["n_episodes"] = int(hp_overrides["n_episodes"])
    try:
        _, scores = run_training(
            cfg_train,
            save_path=tmp_path,
            hp_overrides=hp_overrides,
            quiet=False,
        )
        return scores
    finally:
        try:
            os.remove(tmp_path)
        except FileNotFoundError:
            pass


def run_hyperparameter_sweep(cfg: dict[str, Any], *, checkpoint_dir: Path | None = None) -> dict[str, list[tuple[str, list[float]]]]:
    """
    Run a report-style one-factor-at-a-time sweep with a shared default curve.

    Each sweep block contributes three lines to its subplot, but the default line is
    trained only once and then reused across all blocks. With three 3-value blocks,
    this yields 7 trainings total rather than 9.
    """
    sweep_cfg = cfg["hyperparameter_sweep"]
    n_episodes = int(sweep_cfg["n_episodes"])
    ckpt_root = project_path(checkpoint_dir) if checkpoint_dir is not None else project_path(cfg["paths"]["checkpoints"])
    ckpt_root.mkdir(parents=True, exist_ok=True)

    blocks: list[dict[str, Any]] = []
    shared_defaults: dict[str, Any] = {}
    for block in sweep_cfg["experiments"]:
        exp_name = str(block["name"])
        param = str(block["param"])
        values = list(block["values"])
        labels = list(block["labels"])
        if len(values) != len(labels):
            raise ValueError(f"values/labels length mismatch in experiment: {exp_name}")
        default_idx = _default_index_from_second_largest(values)
        shared_defaults[param] = values[default_idx]
        blocks.append(
            {
                "name": exp_name,
                "param": param,
                "values": values,
                "labels": labels,
                "default_idx": default_idx,
            }
        )

    default_desc = ", ".join(f"{param}={value}" for param, value in shared_defaults.items())
    print(f"\n[默认配置] 共享 default 曲线 | {default_desc}")
    default_scores = _run_single_sweep_training(
        cfg,
        checkpoint_dir=ckpt_root,
        hp_overrides={**shared_defaults, "n_episodes": n_episodes},
        checkpoint_name="tmp_sweep_shared_default.pth",
    )

    results: dict[str, list[tuple[str, list[float]]]] = {}
    for block in blocks:
        exp_name = str(block["name"])
        values = list(block["values"])
        labels = list(block["labels"])
        default_idx = int(block["default_idx"])
        rows: list[tuple[str, list[float]] | None] = [None] * len(values)
        rows[default_idx] = (labels[default_idx], default_scores)

        for idx, (val, label) in enumerate(zip(values, labels, strict=True)):
            if idx == default_idx:
                continue
            param = str(block["param"])
            print(f"\n[实验] {exp_name} = {label}")
            scores = _run_single_sweep_training(
                cfg,
                checkpoint_dir=ckpt_root,
                hp_overrides={**shared_defaults, param: val, "n_episodes": n_episodes},
                checkpoint_name=f"tmp_{param}_{_safe_label_for_filename(label)}.pth",
            )
            rows[idx] = (label, scores)
        if any(row is None for row in rows):
            raise RuntimeError(f"Incomplete sweep results for experiment: {exp_name}")
        results[exp_name] = [row for row in rows if row is not None]

    return results
