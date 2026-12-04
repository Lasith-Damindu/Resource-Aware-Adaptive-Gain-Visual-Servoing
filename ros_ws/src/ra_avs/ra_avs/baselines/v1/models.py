# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Critic Q(s, a) and actor pi(s) networks."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _mlp(inp: int, hidden: Sequence[int], out: int,
         out_act: nn.Module | None = None) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(inp, h), nn.ReLU()]
        inp = h
    layers.append(nn.Linear(inp, out))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


def _as_batch(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 1:
        return x.unsqueeze(0)
    if x.dim() > 2:
        return x.reshape(x.size(0), -1)
    return x


class QNetwork(nn.Module):
    """Q_theta(s, a) -> scalar, input is ``concat(s, a)``."""

    def __init__(self, state_dim: int = 6, action_dim: int = 1, hidden: Sequence[int] = (64, 32)):
        super().__init__()
        self.net = _mlp(state_dim + action_dim, hidden, 1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([_as_batch(s), _as_batch(a)], dim=-1)).squeeze(-1)


class ActionFunction(nn.Module):
    """Deterministic actor pi_phi(s) in [-1, 1]^action_dim (tanh output)."""

    def __init__(self, state_dim: int = 6, action_dim: int = 1, hidden: Sequence[int] = (32, 32)):
        super().__init__()
        self.net = _mlp(state_dim, hidden, action_dim, nn.Tanh())

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(_as_batch(s))
