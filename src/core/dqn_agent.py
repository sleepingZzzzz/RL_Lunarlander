"""Double DQN agent with soft target updates and epsilon-greedy exploration."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .q_network import QNetwork
from .replay_buffer import ReplayBatch, ReplayBuffer
from ..utils.paths import project_relpath


def resolve_torch_device(device_cfg: Any) -> torch.device:
    """
    Map config/CLI ``device`` to ``torch.device``.

    - ``auto``: use CUDA if available, else CPU
    - ``cpu``: CPU
    - ``cuda`` → ``cuda:0``; ``cuda:N`` → N-th GPU
    - integer ``N`` (e.g. YAML ``device: 0``) → ``cuda:N``
    - string ``\"0\"`` / ``\"1\"`` → ``cuda:0``, ``cuda:1``
    """
    if device_cfg is None:
        device_cfg = "auto"
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_cfg == "cpu":
        return torch.device("cpu")

    if isinstance(device_cfg, int):
        if device_cfg < 0:
            raise ValueError(f"Invalid GPU index: {device_cfg}")
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested GPU cuda:{device_cfg} but CUDA is not available. "
                "Install a CUDA-enabled PyTorch build and NVIDIA drivers, "
                "or set device to cpu / auto in config.yaml."
            )
        return torch.device(f"cuda:{device_cfg}")

    s = str(device_cfg).strip().lower()
    if s == "cuda":
        s = "cuda:0"
    if s.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested CUDA but it is not available. "
                "Use device: cpu or auto in config.yaml, or install CUDA PyTorch."
            )
        return torch.device(s)
    if s.isdigit():
        idx = int(s)
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested GPU cuda:{idx} but CUDA is not available. "
                "Use device: cpu or auto, or install CUDA PyTorch."
            )
        return torch.device(f"cuda:{idx}")

    raise ValueError(
        f"Unknown device {device_cfg!r}. "
        "Use auto, cpu, cuda, cuda:N, or integer N (e.g. 0 for first GPU)."
    )


class DQNAgent:
    def __init__(self, state_size: int, action_size: int, hp: dict[str, Any]) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.hp = hp

        self.device = resolve_torch_device(hp.get("device", "cuda:0"))

        seed = int(hp["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        dueling = bool(hp.get("dueling", False))
        self.qnetwork_local = QNetwork(state_size, action_size, seed, dueling=dueling).to(self.device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed, dueling=dueling).to(self.device)
        self.qnetwork_target.load_state_dict(self.qnetwork_local.state_dict())

        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=float(hp["lr"]))
        self.memory = ReplayBuffer(
            int(hp["buffer_size"]),
            int(hp["batch_size"]),
            self.device,
            prioritized=bool(hp.get("prioritized_replay", False)),
            alpha=float(hp.get("per_alpha", 0.6)),
            beta_start=float(hp.get("per_beta_start", 0.4)),
            beta_frames=int(hp.get("per_beta_frames", 100_000)),
            priority_eps=float(hp.get("per_priority_eps", 1.0e-5)),
            use_n_step=bool(hp.get("use_n_step", False)),
            n_step=int(hp.get("n_step", 3)),
            gamma=float(hp["gamma"]),
        )
        self.t_step = 0
        self.epsilon = float(hp["eps_start"])
        self.use_n_step = bool(hp.get("use_n_step", False))

        loss_name = str(hp.get("loss", "mse")).strip().lower()
        if loss_name in ("smooth_l1", "huber"):
            self.criterion: nn.Module = nn.SmoothL1Loss(reduction="none")
        elif loss_name == "mse":
            self.criterion = nn.MSELoss(reduction="none")
        else:
            raise ValueError(f"training.loss must be 'mse', 'smooth_l1', or 'huber', got {loss_name!r}")
        self.grad_clip_norm = float(hp.get("grad_clip_norm", 0.0))

    def step(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray,
        terminated: bool, truncated: bool = False,
    ) -> None:
        self.memory.add(state, action, reward, next_state, terminated, truncated)
        self.t_step = (self.t_step + 1) % int(self.hp["update_every"])
        if self.t_step == 0 and len(self.memory) >= int(self.hp["batch_size"]):
            experiences = self.memory.sample()
            self._learn(experiences)

    def act(self, state: np.ndarray) -> int:
        if self.epsilon > 0 and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state_t)
        self.qnetwork_local.train()
        return int(action_values.argmax(dim=1).item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(float(self.hp["eps_end"]), self.epsilon * float(self.hp["eps_decay"]))

    @torch.no_grad()
    def _td_targets(self, experiences: ReplayBatch) -> torch.Tensor:
        next_states = experiences.next_states
        next_actions = self.qnetwork_local(next_states).argmax(dim=1, keepdim=True)
        q_next = self.qnetwork_target(next_states).gather(1, next_actions)
        gamma = float(self.hp["gamma"])
        discount = gamma ** experiences.horizons if self.use_n_step else gamma
        return experiences.rewards + discount * q_next * (1.0 - experiences.terminals)

    def _learn(self, experiences: ReplayBatch) -> None:
        states = experiences.states
        actions = experiences.actions
        weights = experiences.weights

        q_targets = self._td_targets(experiences)
        q_expected = self.qnetwork_local(states).gather(1, actions)

        td_errors = q_expected - q_targets
        per_sample_loss = self.criterion(q_expected, q_targets)
        loss = (weights * per_sample_loss).mean()
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()
        self.memory.update_priorities(experiences.indices, td_errors)

        tau = float(self.hp["tau"])
        for target_param, local_param in zip(
            self.qnetwork_target.parameters(),
            self.qnetwork_local.parameters(),
            strict=True,
        ):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, path: str) -> None:
        torch.save(self.qnetwork_local.state_dict(), path)
        print(f"模型已保存至 {project_relpath(path)}")

    def load(self, path: str) -> None:
        try:
            state = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if isinstance(state, dict) and any(str(k).startswith("net.") for k in state):
            # Backward compatibility for checkpoints saved before QNetwork was split
            # into feature/q_head or feature/value_head/advantage_head modules.
            state = {
                "feature.0.weight": state["net.0.weight"],
                "feature.0.bias": state["net.0.bias"],
                "feature.2.weight": state["net.2.weight"],
                "feature.2.bias": state["net.2.bias"],
                "q_head.weight": state["net.4.weight"],
                "q_head.bias": state["net.4.bias"],
            }
        self.qnetwork_local.load_state_dict(state)
        self.qnetwork_target.load_state_dict(state)
        print(f"模型已从 {project_relpath(path)} 加载")
