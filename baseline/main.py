"""
Entry point for the refactored Lunar Lander DQN project.

Run from the project root, e.g.:

    python main.py --mode full
    python main.py --mode train --episodes 800
    python main.py --mode test --checkpoint checkpoints/dqn_lunar_lander.pth
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.evaluate import load_agent_for_eval, run_evaluation
from src.experiments.hyperparam import run_hyperparameter_sweep
from src.experiments.report_figures import (
    plot_hyperparameter_results,
    plot_test_rewards,
    plot_training_rewards,
)
from src.experiments.train import run_training


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return data


def resolve_cfg_paths(cfg: dict, root: Path) -> dict:
    cfg = deepcopy(cfg)
    paths = dict(cfg["paths"])
    paths["results"] = str((root / paths["results"]).resolve())
    paths["checkpoints"] = str((root / paths["checkpoints"]).resolve())
    cfg["paths"] = paths
    return cfg


def merge_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = deepcopy(cfg)
    t = dict(cfg["training"])
    if args.episodes is not None:
        t["n_episodes"] = int(args.episodes)
    if args.lr is not None:
        t["lr"] = float(args.lr)
    if args.gamma is not None:
        t["gamma"] = float(args.gamma)
    if args.batch_size is not None:
        t["batch_size"] = int(args.batch_size)
    cfg["training"] = t

    if args.env_id is not None:
        cfg["env_id"] = str(args.env_id)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.device is not None:
        cfg["device"] = str(args.device)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="DQN Lunar Lander (refactored)")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml", help="Path to YAML config")
    parser.add_argument("--mode", choices=["train", "test", "full"], default="full", help="Pipeline mode")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Weights for test mode (default: checkpoints/<model_filename> from config)",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override training.n_episodes")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr")
    parser.add_argument("--gamma", type=float, default=None, help="Override training.gamma")
    parser.add_argument("--batch_size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--env_id", type=str, default=None, help="Override env_id (e.g. LunarLander-v3)")
    parser.add_argument("--seed", type=int, default=None, help="Override global seed")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device: auto | cpu | cuda | cuda:N | N (e.g. 0 for GPU 0)",
    )
    parser.add_argument("--no_hyperexp", action="store_true", help="Skip hyperparameter sweep in full mode")
    args = parser.parse_args()

    cfg = resolve_cfg_paths(load_config(args.config), ROOT)
    cfg = merge_cli_overrides(cfg, args)

    results_dir = Path(cfg["paths"]["results"])
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    default_ckpt = ckpt_dir / str(cfg["paths"]["model_filename"])
    ckpt_path = Path(args.checkpoint) if args.checkpoint is not None else default_ckpt

    agent = None
    train_scores: list[float] | None = None

    if args.mode in ("train", "full"):
        print("=" * 60)
        print("阶段 1/3: 训练 DQN Agent")
        print("=" * 60)
        agent, train_scores = run_training(cfg, save_path=ckpt_path)
        assert train_scores is not None
        plot_training_rewards(train_scores, results_dir / "training_rewards.png")

    if args.mode in ("test", "full"):
        print("\n" + "=" * 60)
        print("阶段 2/3: 测试 Agent（100 连续 episode）")
        print("=" * 60)
        if args.mode == "test":
            agent = load_agent_for_eval(cfg, ckpt_path)
        assert agent is not None
        test_scores = run_evaluation(agent, cfg)
        plot_test_rewards(test_scores, results_dir / "test_rewards.png")

    if args.mode == "full" and not args.no_hyperexp:
        print("\n" + "=" * 60)
        print("阶段 3/3: 超参数实验（见 config.yaml）")
        print("=" * 60)
        exp_results = run_hyperparameter_sweep(cfg, checkpoint_dir=ckpt_dir)
        plot_hyperparameter_results(exp_results, results_dir / "hyperparameter_results.png")

    print("\n全部完成！结果已保存至:", results_dir.resolve())


if __name__ == "__main__":
    main()
