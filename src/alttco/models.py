"""PyTorch Actor-Critic PPO policy and RND curiosity networks (float32, MPS/CPU safe)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .config import NUM_ACTIONS, OBS_DIM


def _ortho_init(module: nn.Module, std: float = np.sqrt(2.0), bias: float = 0.0) -> nn.Module:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, std)
        nn.init.constant_(module.bias, bias)
    return module


class ActorCritic(nn.Module):
    """Compact MLP Actor-Critic optimized for low-latency CPU/MPS rollouts."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = NUM_ACTIONS, hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.shared = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.actor = _ortho_init(nn.Linear(hidden, act_dim), std=0.01)
        self.critic = _ortho_init(nn.Linear(hidden, 1), std=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(obs)
        return self.actor(h), self.critic(h).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    @torch.no_grad()
    def act_np(self, obs_np: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
        logits, val = self.forward(t)
        dist = Categorical(logits=logits)
        act = dist.sample()
        logp = dist.log_prob(act)
        return (
            act.cpu().numpy().astype(np.uint8),
            logp.cpu().numpy().astype(np.float32),
            val.cpu().numpy().astype(np.float32),
        )


class RunningMeanStd:
    """Welford running mean/variance tracker for curiosity reward normalization."""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x64 = np.asarray(x, dtype=np.float64)
        if x64.size == 0:
            return
        batch_mean = x64.mean(axis=0)
        batch_var = x64.var(axis=0)
        batch_count = float(x64.shape[0])
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta * delta * self.count * batch_count / tot
        self.var = M2 / tot
        self.count = tot

    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.var, 1e-6))

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": np.asarray(self.mean, dtype=np.float64).copy(),
            "var": np.asarray(self.var, dtype=np.float64).copy(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, object] | None) -> None:
        if not state:
            return
        if "mean" in state:
            self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        if "var" in state:
            self.var = np.asarray(state["var"], dtype=np.float64).copy()
        if "count" in state:
            self.count = float(state["count"])  # type: ignore[arg-type]


class RNDModule(nn.Module):
    """Random Network Distillation curiosity module."""

    def __init__(self, obs_dim: int = OBS_DIM, embed_dim: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.target = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, embed_dim)),
        )
        for p in self.target.parameters():
            p.requires_grad = False

        self.predictor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, embed_dim)),
        )

    def intrinsic_error(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tgt = self.target(obs)
        pred = self.predictor(obs)
        return (pred - tgt).pow(2).mean(dim=-1)
