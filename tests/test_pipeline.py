"""Small deterministic pipeline checks, with no training runs or downloaded assets."""

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

import main
from src.core.dqn_agent import DQNAgent
from src.core.replay_buffer import ReplayBuffer
from src.experiments import train
from src.experiments.evaluate import read_evaluation, save_evaluation
from src.experiments.playback import frames
from src.experiments.rollout import greedy_episode
from src.utils.paths import PROJECT_ROOT


class ShortEnv:
    observation_space = SimpleNamespace(shape=(8,))
    action_space = SimpleNamespace(n=4)

    def __init__(self, length=3):
        self.length = length

    def reset(self, *, seed):
        self.t = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        if self.t >= self.length:
            raise AssertionError("stepped a finished environment")
        self.t += 1
        return np.full(8, self.t, dtype=np.float32), 1.0, self.t == self.length, False, {}

    def render(self):
        return np.full((8, 600, 3), self.t, dtype=np.uint8)

    def close(self):
        pass


def config():
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["device"] = "cpu"
    return cfg


class PipelineTests(unittest.TestCase):
    def test_historical_cli_replays_only_the_requested_checkpoint(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(main, "load_config", return_value=config()),
              patch.object(main, "_make_run_dir", return_value=Path(tmp)),
              patch.object(main, "_train") as train_call,
              patch.object(main, "_test", return_value=[1.0]) as test_call,
              patch.object(main, "_review_run") as review,
              patch.object(main, "plot_test_rewards"),
              patch.object(sys, "argv", ["main.py", "--mode", "test", "--baseline", "--seed", "42",
                                         "--eval-set", "historical", "--checkpoint", "config.yaml", "--replay"])):
            main.main()
            train_call.assert_not_called()
            review.assert_called_once()
            cfg, path, folder = test_call.call_args.args
            self.assertEqual(path, PROJECT_ROOT / "config.yaml")
            self.assertEqual(folder, Path(tmp))
            self.assertEqual(cfg["training"]["loss"], "mse")
            self.assertEqual(cfg["evaluation"]["test_seed"], 42)
            self.assertEqual(cfg["evaluation"]["n_episodes"], 100)

    def test_td_targets_bootstrap_only_at_truncation(self):
        for multi in (False, True):
            hp = train.build_agent_hyperparams(config(), {"gamma": 0.5, "use_n_step": multi})
            agent = DQNAgent(8, 4, hp)
            for param in agent.qnetwork_target.parameters():
                param.detach().zero_()
            agent.qnetwork_target.q_head.bias.detach().fill_(8.0)
            state = np.zeros(8)
            for terminal in [False, True]:
                replay = ReplayBuffer(5, 2, torch.device("cpu"), use_n_step=multi, gamma=0.5)
                replay.add(state, 0, 4, state, False)
                replay.add(state, 0, 2, state, terminal, not terminal)
                targets = agent._td_targets(replay.sample())
                if multi:
                    expected = [2, 5] if terminal else [6, 7]
                else:
                    expected = [2, 8] if terminal else [6, 8]
                self.assertEqual(sorted(targets.flatten().tolist()), expected)

    def test_truncation_flushes_partial_returns_without_crossing_resets(self):
        for terminal in [False, True]:
            replay = ReplayBuffer(10, 2, torch.device("cpu"), use_n_step=True, n_step=3, gamma=0.5)
            s = np.zeros(8)
            replay.add(s, 1, 4, s, False)
            replay.add(s, 0, 2, s, terminal, not terminal)
            replay.add(s, 1, 99, s, False)
            batch = replay.sample()
            self.assertEqual(sorted(batch.horizons.flatten().tolist()), [1, 2])
            self.assertEqual(sorted(batch.rewards.flatten().tolist()), [2, 5])
            self.assertEqual(batch.terminals.sum().item(), 2 * int(terminal))
            self.assertEqual(len(replay.priorities), 0)
            self.assertEqual(len(replay.n_step_queue), 1)

    def test_uniform_sampling_and_priorities(self):
        s = np.zeros(8)
        for prioritized in [True, False]:
            replay = ReplayBuffer(5, 2, torch.device("cpu"), prioritized=prioritized)
            for i in range(8):
                replay.add(s, 1, i, s, False)
            self.assertEqual(len(replay.priorities), 5 if prioritized else 0)
            before = random.getstate()
            batch = replay.sample()
            if not prioritized:
                generator = random.Random()
                generator.setstate(before)
                self.assertEqual(batch.indices.tolist(), generator.sample(range(5), k=2))
                self.assertTrue(torch.all(batch.weights == 1))
            self.assertTrue(torch.isfinite(batch.weights).all())

    def test_greedy_evaluation_preserves_training_randomness(self):
        agent = DQNAgent(8, 4, train.build_agent_hyperparams(config()))
        before = random.getstate()
        eps = agent.epsilon
        ep = greedy_episode(agent, ShortEnv(), 43, 2)
        self.assertTrue(ep.cutoff)
        self.assertEqual(eps, agent.epsilon)
        self.assertEqual(before, random.getstate())

    def test_patience_counts_checks_after_activation_and_resets(self):
        monitor = train.StopMonitor(window=3, minimum=500, threshold=200, patience=6, delta=5)
        for i in range(440, 500, 20):
            self.assertFalse(monitor.update(i, 230)[1])
        self.assertIsNone(monitor.reference)
        monitor.update(500, 230)
        monitor.update(520, 230)
        self.assertEqual(monitor.stale, 1)
        monitor.update(540, 260)
        self.assertEqual(monitor.stale, 0)
        for i in range(1, 7):
            self.assertEqual(monitor.update(540 + 20*i, 210)[1], i == 6)

    def test_reject_overlapping_panels(self):
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            train._check_panels(config(), range(43, 100), range(99, 104), range(400, 430))

    def test_rank_individual_checkpoints_then_select_on_separate_panel(self):
        cfg = config()
        cfg["training"].update(n_episodes=4, max_t=1, greedy_eval_every=1, candidate_count=3)
        # Use an episode counter as a stand-in for weights. No optimization or real environment.
        class FakeAgent:
            def __init__(self, *args):
                self.device = "cpu"
                self.epsilon = 0.0
                self.qnetwork_local = torch.nn.Linear(1, 1, bias=False)
                self.qnetwork_target = torch.nn.Linear(1, 1, bias=False)
                self.episode = 0

            def act(self, state):
                return 0

            def step(self, state, action, reward, next_state, terminated, truncated):
                assert truncated and not terminated
                self.episode += 1
                self.qnetwork_local.weight.detach().fill_(self.episode)

            def decay_epsilon(self):
                pass

            def save(self, path):
                self.saved = self.qnetwork_local.weight.item()

        def panel(agent, env, seeds, max_t):
            table = [10, 40, 30, 20] if len(seeds) == 8 else [0, 20, 50, 30]
            return {"mean": table[int(agent.qnetwork_local.weight.item()) - 1]}

        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(train, "make_env", side_effect=lambda _: ShortEnv()),
              patch.object(train, "DQNAgent", FakeAgent),
              patch.object(train, "_panel_scores", side_effect=panel)):
            history = Path(tmp) / "history.json"
            agent, _ = train.run_training(cfg, save_path=Path(tmp) / "a.pth", history_path=history, quiet=True)
            data = json.loads(history.read_text())
            self.assertEqual([e["episode"] for e in data["finalists"]], [2, 3, 4])
            self.assertEqual(data["selected_episode"], 3)
            self.assertEqual(agent.saved, 3)

    def test_trace_roundtrip_and_synchronized_playback(self):
        agent = SimpleNamespace(epsilon=0.4, act=lambda _: 0)
        pair = [greedy_episode(agent, ShortEnv(n), 43, 10) for n in [1, 3]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_evaluation(folder, config(), PROJECT_ROOT / "config.yaml", [pair[0]], 1, "cpu")
            env_id, loaded = read_evaluation(folder)
            np.testing.assert_array_equal(loaded[0].states, pair[0].states)
        with patch("src.experiments.playback.make_env", side_effect=[ShortEnv(1), ShortEnv(3)]):
            images = list(frames(env_id, [loaded[0], pair[1]]))
        self.assertEqual(len(images), 4)
        np.testing.assert_array_equal(images[1][:, :600], images[-1][:, :600])
        self.assertNotEqual(images[1][-1, -1, 0], images[-1][-1, -1, 0])
