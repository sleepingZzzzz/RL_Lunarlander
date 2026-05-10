"""Hyperparameter sensitivity sweeps (assignment requirement)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .train import run_training


def _safe_label_for_filename(label: str) -> str:
    s = re.sub(r"[^\w.\-]+", "_", label.strip())
    return s.strip("_") or "run"


def run_hyperparameter_sweep(cfg: dict[str, Any], *, checkpoint_dir: Path | None = None) -> dict[str, list[tuple[str, list[float]]]]:
    """
    For each experiment block in ``cfg['hyperparameter_sweep']['experiments']``,
    train with each value and collect episode scores.

    Temporary checkpoints are written under ``checkpoint_dir`` then deleted.
    """
    sweep_cfg = cfg["hyperparameter_sweep"]
    n_episodes = int(sweep_cfg["n_episodes"])
    ckpt_root = checkpoint_dir or Path(cfg["paths"]["checkpoints"])
    ckpt_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[tuple[str, list[float]]]] = {}

    for block in sweep_cfg["experiments"]:
        exp_name = str(block["name"])
        param = str(block["param"])
        values = list(block["values"])
        labels = list(block["labels"])
        if len(values) != len(labels):
            raise ValueError(f"values/labels length mismatch in experiment: {exp_name}")

        results[exp_name] = []
        for val, label in zip(values, labels, strict=True):
            print(f"\n[实验] {exp_name} = {label}")
            hp_overrides = {param: val, "n_episodes": n_episodes}
            tmp_name = f"tmp_{param}_{_safe_label_for_filename(label)}.pth"
            tmp_path = ckpt_root / tmp_name

            cfg_train = dict(cfg)
            cfg_train["training"] = dict(cfg["training"])
            cfg_train["training"]["n_episodes"] = n_episodes

            _, scores = run_training(
                cfg_train,
                save_path=tmp_path,
                hp_overrides=hp_overrides,
                quiet=False,
            )
            results[exp_name].append((label, scores))
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass

    return results
