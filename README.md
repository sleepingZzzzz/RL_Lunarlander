# Project 2 — Lunar Lander (refactored DQN)

This folder contains the **refactored** pipeline under `src/`. The **`baseline/`** tree is a **frozen reference snapshot** (refactored layout + old configs): do **not** change it when iterating. All new structure, training policy, and experiments are developed in the **root project** (`main.py`, `config.yaml`, `src/`) **relative to** that baseline.

## Layout

- `main.py` — CLI entry (loads `config.yaml` from project root)
- `config.yaml` — hyperparameters, paths, sweep definitions
- `src/core/` — `LunarLander` factory + `QNetwork`, `ReplayBuffer`, `DQNAgent`
- `src/plots/` — plotting utilities (style, smoothing, save)
- `src/experiments/` — train / evaluate / hyperparameter sweep / report figures
- `baseline/` — **read-only reference** (not imported by `src/`); compare against it in reports but edit only the root project

## Setup

```bash
pip install -r requirements.txt
```

Box2D is required for Lunar Lander. On Windows, if wheels fail, follow Gymnasium Box2D troubleshooting.

**Environment ID:** The course PDF names `LunarLander-v2`. Current Gymnasium versions deprecate `v2` and require `LunarLander-v3` (same discrete task; fixes determinism / obs bounds — see Gymnasium docs). Default in `config.yaml` is `LunarLander-v3`.

**NumPy vs PyTorch:** `requirements.txt` already pins NumPy to `>=1.24,<2.0`, because some PyTorch builds used in course environments are not ABI-compatible with NumPy 2.x. If your environment already installed NumPy 2.x, rerun `pip install -r requirements.txt` or explicitly run `pip install "numpy>=1.24,<2.0"`.

## Run

From this directory (`P2/`):

```bash
python main.py --mode full
```

Fast iteration (1 seed + 1 config, train+test only):

```bash
python main.py --mode quick
```

Structure comparison (1 seed + 3 configs, train+test):

```bash
python main.py --mode structcmp
```

Config robustness check (5 seeds + same config, train+test):

```bash
python main.py --mode seedcmp
```

Hyperparameter sweep only (no baseline train/test stages):

```bash
python main.py --mode sweep
```

Train only:

```bash
python main.py --mode train --episodes 1000
```

Test only (loads checkpoint from `config.yaml` paths unless `--checkpoint` is set):

```bash
python main.py --mode test --checkpoint checkpoints/dqn_lunar_lander.pth
```

Visualize a trained policy with live rendering and automatic mp4 export:

```bash
python main.py --mode visualize --checkpoint results/runs/<your_run>/checkpoints/seedcmp_seed42.pth
```

By default, `visualize` runs 10 greedy episodes, opens the Box2D window with `render_mode: human`, and also saves one concatenated mp4 containing all displayed episodes.

Skip the long hyperparameter sweep:

```bash
python main.py --mode full --no_hyperexp
```

Override a few knobs without editing YAML:

```bash
python main.py --mode train --env_id LunarLander-v3 --lr 5e-4 --episodes 500
```

## Outputs

Each run writes outputs into a new timestamped folder under `results/runs/`.
You can rename the run folder afterwards to label good experiments.
Project configs and CLI examples use **relative paths** (for example `results/...` or `checkpoints/...`) rather than machine-specific absolute paths, so the same commands work after moving the repo to another machine.

Figures are written under `<run>/results/`:

- `training_rewards.png`
- `test_rewards.png`
- `hyperparameter_results.png` (full mode unless `--no_hyperexp`)
- `visualization_rollout.mp4` (`--mode visualize`, default filename controlled by `visualization.video_filename`)

Weights are written under `<run>/checkpoints/` (default filename from `config.yaml`).

## Notes

- Default `env_id` is `LunarLander-v3` (required by current Gymnasium; PDF text may still say v2 — note this in your report).
- Default `device` in `config.yaml` is `cuda:0` (first GPU). Previously `auto` picked CPU when `torch.cuda.is_available()` was false (e.g. CPU-only PyTorch or missing drivers). Use `device: cpu` or `--device cpu` if no GPU; use `auto` to prefer GPU when available without hard-coding an index.
- Solved criterion (per assignment): average score ≥ 200 over 100 consecutive episodes (evaluation uses `evaluation.n_episodes`).
- Training early-stop / `save_mode=best` use a rolling monitor controlled by `training.early_stop_metric`: **`explore`** = `TrainAvg(window)` on ε-greedy returns; **`greedy`** = every `greedy_eval_every` training episodes, run a small greedy-eval batch and track `GreedyAvg(window)`. The default schedule uses `K=1` early, then switches to `K=3` once a short greedy average reaches the upgrade threshold. Early stopping uses `monitor_window`, `early_stop_threshold`, `early_stop_patience`, and `early_stop_min_delta` instead of a fixed post-solve buffer.
- `training.dueling` toggles a Dueling DQN head: the network splits into a scalar state-value stream and an action-advantage stream, then recombines them as `Q(s, a) = V(s) + (A(s, a) - mean(A(s, ·)))`. This can help when many states have similar action values and only a few actions matter.
- `training.prioritized_replay` toggles PER. When enabled, replay samples with larger TD error are drawn more often, and importance-sampling weights (`per_beta_start` → `1.0` over `per_beta_frames`) correct the loss to reduce sampling bias. `per_alpha` controls how strongly priorities affect sampling.
- `training.use_n_step` toggles multi-step TD targets. With `n_step: 3`, the buffer stores 3-step returns before bootstrapping, which can propagate reward information faster than plain 1-step TD.
- TD loss: `training.loss` is `smooth_l1` (Huber) or `mse`. Optional `training.grad_clip_norm` (>0) applies `clip_grad_norm_` on the local Q-network after each backward.
- `visualization` controls qualitative policy demos. The default setup runs 10 greedy episodes, displays the environment, and records all episodes into a single mp4 with a small score overlay. This is useful for showing where the learned policy gains or loses reward instead of relying only on scalar metrics.
