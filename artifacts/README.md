# LunarLander experiment records

This directory contains the development and holdout summaries for the [paper (PDF)](../paper/lunarlander.pdf), one [checkpoint](weights/exp04/seed44.pth) and recorded actions for three demonstration scenes. The [project README](../README.md) explains how to evaluate the checkpoint, replay the comparison and build the paper.

## What you can reproduce

| Task | Files to use |
| --- | --- |
| Run Experiment 4, training seed 44, on the 200 holdout scenes | [Model weights](weights/exp04/seed44.pth) and [reference results](holdout/checkpoints.csv) |
| Compare the 11 development configurations (Table 2) | [Training settings](debug/training.json), [summary](debug/summary.csv) and [development plot](debug/comparison.png) |
| Recompute holdout means and outcomes (Table 4) | [15 checkpoint records](holdout/checkpoints.csv) and [group statistics](holdout/summary.csv) |
| Check paired differences and leave-one-seed-out results (Figure 4 and Table 8) | [Paired differences](holdout/paired.csv) and [checkpoint means](holdout/checkpoints.csv) |
| Replay the baseline and selected policy together | [Baseline traces](replay/exp01/), [final traces](replay/exp04/) and [comparison video](comparison.mp4) |

The holdout table contains one row per evaluated checkpoint. Only the weights for Experiment 4, seed 44, are included. Repeating every rollout would require the other 14 checkpoints.

The [LaTeX source](../paper/lunarlander.tex) and [TikZ figures](../paper/figures/) reproduce the paper's plots from embedded values. Independently recomputing the candidate rankings and stopping trends (Tables 3 and 7) requires the full training histories. Recomputing the landing diagnostics in Appendix C requires the full holdout trajectories. These archives are outside the repository.

## Evaluation sets

All policies use the discrete `LunarLander-v3` environment. An experiment number identifies a training configuration. A training seed identifies a run within that configuration. A reset seed identifies a scene shared by the policies.

| Set | Reset seeds | Scope and purpose |
| --- | --- | --- |
| [Original course evaluation](../NeurReps_2024_Template/pmlr-sample.pdf) | 43–142 | 100 episodes per policy. These scenes overlapped training reset seeds and informed later experiments. |
| [Development](debug/summary.csv) | 1,500,001–1,500,200 | 53 policies across 11 configurations. Used to select Experiment 4 and the demonstration checkpoint. |
| [Holdout](holdout/summary.csv) | 2,000,001–2,000,200 | 15 policies across Experiments 1, 3 and 4. Evaluated after selection. |

Development and holdout evaluations used greedy actions with exploration disabled. Each policy in a set faced the same 200 scenes. In the summary tables, `n_scenes` counts episodes across policies. For five training seeds, that gives 1,000 episodes on 200 distinct scenes. Experiment 11 had three training seeds and 600 development episodes.

## Check the holdout results

In [checkpoints.csv](holdout/checkpoints.csv), `mean_return` and `scene_std` describe one policy across 200 scenes. In [summary.csv](holdout/summary.csv), `mean_of_means` and `std_of_means` describe the five policy means. Both standard deviations use the population formula. The [holdout figure](holdout/comparison.png) shows the five training seeds separately.

Run this Python snippet from the repository root to check the included weights against their recorded SHA-256 hash and recompute the three means and standard deviations. It uses only the standard library.

```python
import csv
import hashlib
from pathlib import Path
from statistics import mean, pstdev

root = Path("artifacts")
with (root / "holdout/checkpoints.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))

demo = next(r for r in rows if r["exp"] == "4" and r["seed"] == "44")
weights = (root / "weights/exp04/seed44.pth").read_bytes()
if hashlib.sha256(weights).hexdigest() != demo["checkpoint_sha256"]:
    raise ValueError("Checkpoint hash mismatch")

for exp in ("1", "3", "4"):
    scores = [float(r["mean_return"]) for r in rows if r["exp"] == exp]
    print(f"Exp {exp}  {mean(scores):.2f} ± {pstdev(scores):.2f}")
```

For [paired comparisons](holdout/paired.csv), subtract the reference policy's mean from Experiment 4's mean for the same training seed. Average the five differences before rounding. The result is +17.09 against Experiment 1 and +3.43 against Experiment 3. The `positive` column counts training seeds with a positive difference.

To reproduce Table 8, omit one training seed at a time and average the four remaining differences. Against Experiment 3, the result ranges from −1.66 without seed 44 to +9.53 without seed 42.

### Episode outcomes

- `below_200` counts returns below 200, regardless of how the episode ended.
- `at_rest` denotes a terminal reward of +100. This can include landings outside the target pad.
- `body_contact` is inferred from a terminal reward of −100 after checking the horizontal boundary. The recorded outcome cannot identify the precise collision point.
- `out_of_bounds` and `time_limit` count exits from the horizontal range and episodes truncated by the environment, respectively.

Appendix C examines repeated side thrust during timeouts. In 61 of Experiment 4's 78 timeouts, both legs stayed in contact throughout the final 150 steps and a side engine fired at least once in each 50-step block. Figure 5 compares five policies on reset seed 2,000,139. The replay excerpts below cover different scenes.

## Training and checkpoint selection

[Training settings](debug/training.json) retain the recorded fields for each configuration. Older snapshots omit some defaults. The archived weights for Experiments 1–3 and 9–11 were evaluated again without retraining. Experiments 4–8 were trained under the current protocol.

| Protocol | Experiments | How the policy was selected |
| --- | --- | --- |
| V2 | 1, 2 | Track the 100-episode exploratory training average. Continue for up to 100 more episodes after reaching 200 and retain the best average. |
| V3 | 3, 9, 10, 11 | Monitor greedy performance every 10 episodes, increasing from one to three evaluation scenes. Use a rolling score and patience. |
| V4 | 4–8 | Monitor eight fixed scenes every 20 episodes. Rank individual checkpoints and compare the top three on 30 separate scenes. |

Under [V4](../config.yaml), training episode `i` starts with reset seed `seed + i`, starting at `i = 1`. The budget is 1,000 episodes. The [trainer](../src/experiments/train.py) monitors reset seeds 10,000,001–10,000,008. Starting at episode 500, a three-check mean of at least 200 activates patience. An improvement of more than five points over the reference resets the counter. Six consecutive checks without that improvement stop training.

Each checkpoint's own eight-scene mean determines its rank. The top three compete on reset seeds 11,000,001–11,000,030. The highest 30-scene mean determines the saved weights. In Experiment 4, seed 44, the checkpoint from episode 680 led on eight scenes. After training stopped at episode 820, the 30-scene comparison selected the checkpoint from episode 800 (Figure 2).

Blank cells indicate missing historical records. Training costs refer to the original training run and should be counted once even when the same checkpoint appears in multiple evaluations. Timings depend on the machine and concurrent workloads.

## Replay data

The [baseline](replay/exp01/test_summary.json) and [final](replay/exp04/test_summary.json) excerpts use training seed 44 and the first three holdout scenes, 2,000,001–2,000,003. Each folder contains a three-episode summary and a `trajectories.npz` archive. The baseline summary records the original checkpoint path for provenance. Playback uses the saved actions and requires no baseline weights. The [single-policy video](../display.mp4) and [comparison video](comparison.mp4) show these same scenes at 30 frames per second.
