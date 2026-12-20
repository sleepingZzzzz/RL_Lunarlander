"""Training and checkpoint selection for Double DQN on LunarLander."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env
from ..utils.paths import project_path, project_relpath
from .rollout import greedy_episode


def build_agent_hyperparams(cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    t = cfg["training"]
    hp: dict[str, Any] = {
        "lr": float(t["lr"]),
        "gamma": float(t["gamma"]),
        "batch_size": int(t["batch_size"]),
        "buffer_size": int(t["buffer_size"]),
        "tau": float(t["tau"]),
        "eps_start": float(t["eps_start"]),
        "eps_end": float(t["eps_end"]),
        "eps_decay": float(t["eps_decay"]),
        "update_every": int(t["update_every"]),
        "n_episodes": int(t["n_episodes"]),
        "max_t": int(t["max_t"]),
        "seed": int(cfg["seed"]),
        "device": cfg.get("device", "cuda:0"),
        "loss": str(t.get("loss", "mse")),
        "grad_clip_norm": float(t.get("grad_clip_norm", 0.0)),
        "dueling": bool(t.get("dueling", False)),
        "prioritized_replay": bool(t.get("prioritized_replay", False)),
        "per_alpha": float(t.get("per_alpha", 0.6)),
        "per_beta_start": float(t.get("per_beta_start", 0.4)),
        "per_beta_frames": int(t.get("per_beta_frames", 100_000)),
        "per_priority_eps": float(t.get("per_priority_eps", 1.0e-5)),
        "use_n_step": bool(t.get("use_n_step", False)),
        "n_step": int(t.get("n_step", 3)),
    }
    if overrides:
        hp.update(overrides)
    return hp


@dataclass
class StopMonitor:
    window: int
    minimum: int
    threshold: float
    patience: int
    delta: float
    reference: float | None = None
    stale: int = 0
    values: deque[float] = field(init=False)

    def __post_init__(self):
        if self.window < 1 or self.patience < 1 or self.delta < 0 or self.minimum < 0:
            raise ValueError("Invalid early stopping configuration")
        self.values = deque(maxlen=self.window)

    def update(self, episode: int, score: float) -> tuple[float | None, bool]:
        self.values.append(score)
        if len(self.values) < self.window:
            return None, False
        trend = float(np.mean(self.values))
        if self.reference is None:
            if episode >= self.minimum and trend >= self.threshold:
                self.reference = trend
        elif trend > self.reference + self.delta:
            self.reference = trend
            self.stale = 0
        else:
            self.stale += 1
        return trend, self.stale >= self.patience


def _panel_scores(agent, env, seeds: range, max_t: int) -> dict:
    episodes = [greedy_episode(agent, env, seed, max_t) for seed in seeds]
    scores = [ep.score for ep in episodes]
    return {
        "scores": scores, "mean": float(np.mean(scores)),
        "steps": sum(len(ep.actions) for ep in episodes),
        "seconds": sum(ep.seconds for ep in episodes),
    }


def _check_panels(cfg: dict, training: range, validation: range, selection: range) -> None:
    ev = cfg["evaluation"]
    first = int(ev["test_seed"]) + 1
    evaluation = range(first, first + int(ev["n_episodes"]))
    panels = {"training": training, "validation": validation, "selection": selection, "evaluation": evaluation}
    for name, seeds in panels.items():
        if not seeds or seeds.start < 0:
            raise ValueError(f"Invalid seed range for {name}")
        for other, values in panels.items():
            if name != other and seeds.start < values.stop and values.start < seeds.stop:
                raise ValueError(f"Overlapping reset seeds for {name} and {other}")


def run_training(
    cfg: dict[str, Any],
    *,
    save_path: Path | str | None = None,
    hp_overrides: dict[str, Any] | None = None,
    quiet: bool = False,
    history_path: Path | None = None,
) -> tuple[DQNAgent, list[float]]:
    """Train with a fixed validation panel and an independent candidate selection panel."""
    started = perf_counter()
    hp = build_agent_hyperparams(cfg, hp_overrides)
    t = cfg["training"]
    metric = str(t.get("early_stop_metric", "greedy")).lower()
    save_mode = str(t.get("save_mode", "best")).lower()
    if metric not in ("greedy", "explore") or save_mode not in ("best", "solve"):
        raise ValueError("Invalid early_stop_metric or save_mode")
    fixed = bool(t.get("fixed_episode_budget", False))
    monitor = StopMonitor(
        int(t.get("monitor_window", 3)), int(t.get("min_train_episodes", 500)),
        float(t.get("early_stop_threshold", 200)), int(t.get("patience_checks", 6)),
        float(t.get("early_stop_min_delta", 5)),
    )
    every = int(t.get("greedy_eval_every", 20))
    keep = int(t.get("candidate_count", 3))
    cap, max_t = int(hp["n_episodes"]), int(hp["max_t"])
    if min(every, keep, cap, max_t) <= 0:
        raise ValueError("Training length, validation interval and candidate count must be positive")
    seeds = range(hp["seed"] + 1, hp["seed"] + cap + 1)
    val_first = int(t.get("validation_first_seed", 10_000_001))
    validation = range(val_first, val_first + int(t.get("greedy_eval_episodes", 8)))
    sel_first = int(t.get("selection_first_seed", 11_000_001))
    selection = range(sel_first, sel_first + int(t.get("selection_episodes", 30)))
    _check_panels(cfg, seeds, validation, selection)
    if save_path is None:
        save_path = Path(cfg["paths"]["checkpoints"]) / cfg["paths"]["model_filename"]
    out = project_path(save_path)
    scores, history, checks, finalists = [], [], [], []
    candidates = []
    total_steps = 0
    stop_reason = "budget"
    with ExitStack() as stack:
        env = stack.enter_context(closing(make_env(cfg["env_id"])))
        val_env = stack.enter_context(closing(make_env(cfg["env_id"])))
        agent = DQNAgent(int(env.observation_space.shape[0]), int(env.action_space.n), hp)
        if not quiet:
            print(f"Train | seed {hp['seed']} | {agent.device} | {metric} | up to {cap} episodes")
        for episode, seed in enumerate(seeds, 1):
            start = perf_counter()
            state, _ = env.reset(seed=seed)
            score = 0.0
            epsilon = agent.epsilon
            for step in range(1, max_t + 1):
                action = agent.act(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                cutoff = step == max_t and not (terminated or truncated)
                agent.step(state, action, reward, next_state, terminated, truncated or cutoff)
                state = next_state
                score += float(reward)
                if terminated or truncated or cutoff:
                    break
            agent.decay_epsilon()
            scores.append(score)
            total_steps += step
            history.append({
                "episode": episode, "reset_seed": seed, "epsilon": epsilon,
                "return": score, "steps": step, "terminated": bool(terminated),
                "truncated": bool(truncated), "local_cutoff": cutoff, "seconds": perf_counter() - start,
            })
            if metric == "greedy" and episode % every != 0 and episode != cap:
                continue
            check = {"episode": episode, "training_steps": total_steps}
            if metric == "greedy":
                check.update(_panel_scores(agent, val_env, validation, max_t))
            else:
                check["mean"] = score
            trend, should_stop = monitor.update(episode, check["mean"])
            check.update(trend=trend, patience_reference=monitor.reference, stale_checks=monitor.stale)
            checks.append(check)
            # Rank greedy checkpoints by their individual panel scores, never by the trend.
            rank_score = check["mean"] if metric == "greedy" else trend
            if save_mode == "best" and rank_score is not None:
                if len(candidates) < keep or rank_score > candidates[-1][0]:
                    weights = {k: v.detach().cpu().clone() for k, v in agent.qnetwork_local.state_dict().items()}
                    candidates.append((rank_score, episode, weights))
                    candidates.sort(key=lambda row: row[0], reverse=True)
                    del candidates[keep:]
            if not quiet:
                print(f"Episode {episode} | train {score:.2f} | {metric} {check['mean']:.2f} | stale {monitor.stale}")
            if should_stop and not fixed:
                stop_reason = "patience"
                break

        selected_episode = episode
        if candidates:
            for score, candidate_episode, weights in candidates:
                agent.qnetwork_local.load_state_dict(weights)
                result = _panel_scores(agent, val_env, selection, max_t)
                finalists.append({"episode": candidate_episode, "monitor_score": score, **result})
            best = max(range(len(finalists)), key=lambda i: finalists[i]["mean"])
            _, selected_episode, selected_weights = candidates[best]
            agent.qnetwork_local.load_state_dict(selected_weights)
            agent.qnetwork_target.load_state_dict(selected_weights)

    out.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(out))
    if history_path is not None:
        record = {
            "training_seed": hp["seed"], "device": str(agent.device), "hyperparameters": hp,
            "checkpoint": project_relpath(out), "training_steps": total_steps,
            "stop_episode": episode, "stop_reason": stop_reason, "selected_episode": selected_episode,
            "seconds": perf_counter() - started, "episodes": history, "monitor_metric": metric,
            "validation_seeds": list(validation) if metric == "greedy" else [], "checks": checks,
            "selection_seeds": list(selection) if candidates else [], "finalists": finalists,
        }
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    if not quiet:
        print(f"Stopped at {episode} ({stop_reason}) | saved episode {selected_episode}")
    return agent, scores
