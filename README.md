# Double DQN for LunarLander

This project trains a Double DQN agent to land between two flags in Gymnasium’s discrete `LunarLander-v3` environment. The agent uses eight state variables to choose one of four actions. I compared three ways to stop training and select checkpoints, tested changes to the loss, network, replay sampling and return horizon, and built a tool to replay two policies on the same terrain.

The selected configuration, **Experiment 4**, averaged **236.64** on held-out scenes across five training seeds. The original baseline averaged **219.55**. The repository includes [one checkpoint for inference](artifacts/weights/exp04/seed44.pth) and [results for all 15 tested policies](artifacts/holdout/checkpoints.csv).

[Paper (PDF)](paper/lunarlander.pdf) · [LaTeX source](paper/) · [Final policy video](display.mp4) · [Side-by-side replay](artifacts/comparison.mp4) · [Experiment records](artifacts/README.md)

## Final evaluation

The evaluation covered five checkpoints per configuration, one for each training seed from 42 to 46. Each policy used greedy actions on the same 200 held-out scenes, with reset seeds 2,000,001–2,000,200. The table reports the mean and population standard deviation of the five **checkpoint means**. The last column counts episodes that ended at the time limit.

| Experiment | Training protocol | Development mean | Holdout mean ± SD | Time limits / 1,000 |
| --- | --- | ---: | ---: | ---: |
| 1 · Baseline | Exploratory returns, MSE | 222.88 | 219.55 ± 18.60 | 133 |
| 3 · Course model | Course greedy monitor, Smooth L1 and clipping | 234.80 | 233.21 ± 13.90 | 155 |
| 4 · Final policy | Fixed validation, MSE | 241.35 | 236.64 ± 19.91 | 78 |

![Held-out return by training seed for the baseline, course model and selected policy](artifacts/holdout/comparison.png)

Experiment 4 averaged 17.09 points above the baseline (4 of 5 paired wins) and 3.43 above the course model (3 of 5). The latter result is sensitive to the training seed. Leaving out one seed at a time gives differences from −1.66 to +9.53. The protocols also differ in training duration, validation cost and implementation details, so these results cannot isolate the effect of early stopping or establish a sample-efficiency gain.

Experiment 4 reached the time limit less often. The evaluator flagged 16 likely body collisions in 1,000 episodes for Experiment 4 and 7 each for the baseline and course model. Training seed 45 accounted for 13 of those 16 cases.

[Per-checkpoint results](artifacts/holdout/checkpoints.csv) · [Holdout summary](artifacts/holdout/summary.csv) · [Paired differences](artifacts/holdout/paired.csv)

## How the policy was chosen

The baseline selected weights using exploratory training returns and allowed up to 100 additional episodes after reaching the target. The course model switched to periodic greedy monitoring. The current protocol separates two decisions.

1. **When to stop training.** Every 20 episodes, evaluate the greedy policy on eight fixed validation scenes. A rolling mean over three checks activates patience once training has reached 500 episodes and the mean reaches 200. Six checks without an improvement of more than five points trigger stopping. Training ends after at most 1,000 episodes.
2. **Which checkpoint to keep.** Rank individual checkpoints by their own eight-scene means. Evaluate the top three on 30 separate scenes and keep the highest-scoring checkpoint for each training seed.

The 30-scene comparison changed the winner in **14 of 25 runs** across Experiments 4–8. In 23 runs, the selected checkpoint preceded the stopping episode. The median gap across all 25 runs was 120 episodes. The discarded checkpoints were never evaluated on the holdout set, so the effect of re-ranking on test return remains unknown.

The development set used another 200 scenes per checkpoint. Experiment 4 had the highest average return across the 11 configurations. It uses a Q-network with two hidden layers of 256 units each, one-step Double DQN targets, uniform replay and mean squared error without gradient clipping. Its five runs averaged 804 training episodes, compared with 713 for the baseline and 818 for the course model.

![Development results for all 11 configurations, with a dot for each training seed](artifacts/debug/comparison.png)

Dueling heads, prioritized experience replay (PER) and three-step targets were tested separately on top of Smooth L1 loss and gradient clipping. None improved the mean consistently across the two greedy protocols. For example, adding three-step targets in Experiment 7 raised mean return by 1.94 points over Experiment 5, but only two of five seeds improved. Inferred body contacts rose from 14 to 92 per 1,000 episodes. The older PER run had only three training seeds. These comparisons do not cover combinations of extensions.

[Training settings](artifacts/debug/training.json) · [Development results](artifacts/debug/summary.csv) · [Protocol details and limitations](artifacts/README.md)

## Run the project

Run all commands from the repository root, where [main.py](main.py) and [config.yaml](config.yaml) live. Use a Python 3.12 environment and install the [pinned dependencies](requirements.txt). The reported runs used Windows, Python 3.12.12, PyTorch 2.7.1+cu118, NumPy 2.2.6, Gymnasium 1.3.0 and Box2D 2.3.10.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The default device, `auto`, selects CUDA when available and otherwise uses the CPU. Use `--device cpu` or `--device cuda:0` to select a device explicitly. Floating-point differences across devices and builds can change greedy actions.

### Evaluate the included checkpoint

The repository includes the [Experiment 4 weights for training seed 44](artifacts/weights/exp04/seed44.pth). You can evaluate this policy without training. Start with a short CPU check on the first three development scenes, reset seeds 1,500,001–1,500,003. The recorded mean return is **240.79**.

```bash
python main.py --mode test --device cpu --seed 44 --eval-set debug --eval-episodes 3 --checkpoint artifacts/weights/exp04/seed44.pth
```

Run the same policy on all 200 holdout scenes to compare against the row with `exp=4` and `seed=44` in [checkpoints.csv](artifacts/holdout/checkpoints.csv). Its recorded mean is **259.41**, with a standard deviation of **25.53** across scenes. The five-seed mean of **236.64** requires aggregating all five Experiment 4 rows.

```bash
python main.py --mode test --device auto --seed 44 --eval-set holdout --checkpoint artifacts/weights/exp04/seed44.pth
```

`--checkpoint` selects the weights. `--seed` sets the agent seed, and `--eval-set` selects the reset seeds. Each test writes `test_summary.json` and `trajectories.npz` under `results/runs/<timestamp>_test/`. The [experiment records](artifacts/README.md) explain how to recompute the comparison from the published tables. Running all 15 policies again would require 14 additional checkpoints.

### Watch or replay

The demonstration uses Experiment 4, training seed 44, chosen on the development set before final testing. The [comparison video](artifacts/comparison.mp4) puts the baseline on the left and the selected policy on the right. Both use training seed 44 and the first three holdout scenes. The earlier finisher stays on its last frame until the other policy finishes.

The repository includes [baseline](artifacts/replay/exp01/) and [final](artifacts/replay/exp04/) action traces. Replay them in a desktop window without loading either model.

```bash
python main.py --mode replay --run artifacts/replay/exp01 --compare-run artifacts/replay/exp04
```

Press **R** to replay, **L** to loop, **Space** to pause and **Left/Right** to change scenes at any time. **Up/Down** adjusts speed and **Esc** exits.

To export a fresh MP4 of the first three development scenes without opening a window, run the following command. The video is saved under `results/runs/<timestamp>_visualize/results/visualization_rollout.mp4`.

```bash
python main.py --mode visualize --device auto --seed 44 --checkpoint artifacts/weights/exp04/seed44.pth --first-seed 1500001 --vis_episodes 3 --render_mode rgb_array
```

### Train a new policy (optional)

```bash
python main.py --mode quick --device auto --seed 44
```

This trains one policy using the current Experiment 4 defaults and evaluates it on the development set. A new training run can produce different weights. `--mode seedcmp` uses all five configured training seeds. `--mode train` skips evaluation. Keep the holdout separate from model selection.

A quick run saves `checkpoints/dqn_lunar_lander.pth` inside `results/runs/<timestamp>_quick/` alongside `training_history.json`, `test_summary.json`, `trajectories.npz` and a `results/` folder for plots. To evaluate the new policy, pass the full path to its weights with `--checkpoint`. The default test path, `checkpoints/dqn_lunar_lander.pth` at the repository root, is separate from each run's output.

## Paper

[Early Stopping and Checkpoint Selection in Double DQN for LunarLander: A Multi-Seed Empirical Study](paper/lunarlander.pdf) is a preprint. Section 5 compares the training protocols and algorithmic extensions. Appendices B and C examine early stopping, sensitivity to individual training seeds and landing behavior on the same terrain.

To rebuild the paper with a LaTeX distribution that includes `latexmk`, BibTeX and TikZ, run the following from the repository root.

```bash
cd paper
latexmk -pdf "-outdir=../results/paper-build" lunarlander.tex
```

The output is `results/paper-build/lunarlander.pdf` relative to the repository root. The [TikZ figures](paper/figures/) include their plotting data, so compilation requires no model weights or training archives.

## Historical material

The [original course report (PDF)](NeurReps_2024_Template/pmlr-sample.pdf) and [historical log](log.md) record **231.46** for Experiment 3 across five training seeds and 100 evaluation scenes per seed. Those scenes overlapped training reset seeds and informed development. The newer holdout evaluation used 200 different scenes per seed. The log's `buffer100` refers to extra training episodes after reaching the target.

[baseline/](baseline/) and [baseline_original/](baseline_original/) are historical snapshots. The current [agent](src/core/dqn_agent.py), [trainer](src/experiments/train.py) and [evaluator](src/experiments/evaluate.py) live under `src/`. The [development batch runner](run_experiments.py) depends on local training archives. The commands above work independently of those archives.
