"""MLP Q-network for discrete actions."""

from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, seed: int = 42, *, dueling: bool = False) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.dueling = bool(dueling)
        self.feature = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        if self.dueling:
            # Dueling DQN factorizes Q(s, a) into a shared state value and per-action advantages.
            self.value_head = nn.Linear(256, 1)
            self.advantage_head = nn.Linear(256, action_size)
        else:
            self.q_head = nn.Linear(256, action_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        if not self.dueling:
            return self.q_head(features)

        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))
