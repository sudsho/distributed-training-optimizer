"""Tiny synthetic model and data for offline CPU smoke tests.

Nothing here needs a GPU or a cluster. A small MLP regressor plus a
deterministic synthetic dataset is enough to exercise the training-time
optimizations (gradient accumulation, checkpointing, mixed precision,
sharded optimizer) and watch the loss go down.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    """Small multi-layer perceptron regressor.

    Deliberately a few layers deep so gradient checkpointing has something
    to recompute.
    """

    def __init__(self, in_dim: int = 16, hidden: int = 32, depth: int = 3, out_dim: int = 1):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_synthetic_data(
    n: int = 256,
    in_dim: int = 16,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic synthetic regression data: y = X w + noise."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g)
    true_w = torch.randn(in_dim, 1, generator=g)
    y = x @ true_w + 0.05 * torch.randn(n, 1, generator=g)
    return x.to(device), y.to(device)


def clone_model(in_dim: int = 16, hidden: int = 32, depth: int = 3, seed: int = 0) -> TinyMLP:
    """Build a fresh model with deterministic init so comparisons are exact."""
    torch.manual_seed(seed)
    return TinyMLP(in_dim=in_dim, hidden=hidden, depth=depth)
