"""Uniform / prioritized experience replay buffer with optional N-step returns."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ReplayBatch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor
    weights: torch.Tensor
    indices: np.ndarray | None


class ReplayBuffer:
    def __init__(
        self,
        buffer_size: int,
        batch_size: int,
        device: torch.device,
        *,
        prioritized: bool = False,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000,
        priority_eps: float = 1.0e-5,
        use_n_step: bool = False,
        n_step: int = 3,
        gamma: float = 0.99,
    ) -> None:
        self.memory: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=buffer_size)
        self.priorities: deque[float] = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.device = device
        self.prioritized = bool(prioritized)
        self.alpha = float(alpha)
        self.beta_start = float(beta_start)
        self.beta_frames = max(int(beta_frames), 1)
        self.priority_eps = float(priority_eps)
        self.sample_count = 0
        self.use_n_step = bool(use_n_step)
        self.n_step = max(int(n_step), 1)
        self.gamma = float(gamma)
        self.n_step_queue: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=self.n_step)

    def _append_transition(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool
    ) -> None:
        self.memory.append((state, action, reward, next_state, done))
        max_priority = max(self.priorities, default=1.0)
        self.priorities.append(float(max_priority))

    def _get_n_step_transition(self) -> tuple[np.ndarray, int, float, np.ndarray, bool]:
        state, action, _, _, _ = self.n_step_queue[0]
        total_reward = 0.0
        next_state = self.n_step_queue[-1][3]
        done = self.n_step_queue[-1][4]

        for idx, (_, _, reward, next_s, terminal) in enumerate(self.n_step_queue):
            total_reward += (self.gamma**idx) * float(reward)
            next_state = next_s
            done = terminal
            if terminal:
                break

        return state, action, total_reward, next_state, done

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        if not self.use_n_step or self.n_step == 1:
            self._append_transition(state, action, reward, next_state, done)
            return

        self.n_step_queue.append((state, action, reward, next_state, done))
        if len(self.n_step_queue) < self.n_step and not done:
            return

        if done:
            while self.n_step_queue:
                s, a, r, ns, d = self._get_n_step_transition()
                self._append_transition(s, a, r, ns, d)
                self.n_step_queue.popleft()
            return

        s, a, r, ns, d = self._get_n_step_transition()
        self._append_transition(s, a, r, ns, d)
        self.n_step_queue.popleft()

    def _beta(self) -> float:
        progress = min(1.0, self.sample_count / self.beta_frames)
        return self.beta_start + progress * (1.0 - self.beta_start)

    def sample(self) -> ReplayBatch:
        if not self.prioritized:
            indices = np.array(random.sample(range(len(self.memory)), k=self.batch_size), dtype=np.int64)
            weights = np.ones(self.batch_size, dtype=np.float32)
        else:
            priorities = np.asarray(self.priorities, dtype=np.float32)
            scaled = np.power(priorities, self.alpha).astype(np.float32, copy=False)
            probs = scaled / scaled.sum()
            indices = np.random.choice(len(self.memory), size=self.batch_size, replace=False, p=probs)
            beta = self._beta()
            self.sample_count += 1
            weights = np.power(len(self.memory) * probs[indices], -beta).astype(np.float32, copy=False)
            weights /= weights.max()

        experiences = [self.memory[int(i)] for i in indices]
        states, actions, rewards, next_states, dones = zip(*experiences)
        states_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(np.array(actions), dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(np.array(rewards), dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(np.array(dones, dtype=np.float32), dtype=torch.float32, device=self.device).unsqueeze(1)
        weights_t = torch.as_tensor(weights, dtype=torch.float32, device=self.device).unsqueeze(1)
        return ReplayBatch(
            states=states_t,
            actions=actions_t,
            rewards=rewards_t,
            next_states=next_states_t,
            dones=dones_t,
            weights=weights_t,
            indices=indices,
        )

    def update_priorities(self, indices: np.ndarray | None, td_errors: torch.Tensor) -> None:
        if not self.prioritized or indices is None:
            return
        td_abs = td_errors.detach().abs().view(-1).cpu().numpy()
        for idx, td in zip(indices, td_abs, strict=True):
            self.priorities[int(idx)] = float(td + self.priority_eps)

    def __len__(self) -> int:
        return len(self.memory)
