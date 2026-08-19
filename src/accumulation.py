"""Gradient accumulation.

Splitting a batch into micro-batches and summing their scaled gradients is
mathematically identical to one gradient step over the full batch. This lets
you train with a large effective batch size while only ever holding one
micro-batch of activations in memory. The functions below make that
equivalence checkable.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def full_batch_grads(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, loss_fn: LossFn
) -> list[torch.Tensor]:
    """Gradients from a single backward pass over the whole batch."""
    model.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    return [p.grad.detach().clone() for p in model.parameters()]


def accumulated_grads(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: LossFn,
    micro_batches: int,
) -> list[torch.Tensor]:
    """Gradients accumulated over ``micro_batches`` splits of the batch.

    Each micro-batch loss is a mean over its rows; scaling by
    ``rows / total_rows`` and summing reproduces the mean over the full
    batch, so the accumulated gradients match ``full_batch_grads`` exactly.
    """
    model.zero_grad(set_to_none=True)
    n = x.shape[0]
    if micro_batches < 1:
        raise ValueError("micro_batches must be >= 1")
    chunks_x = torch.chunk(x, micro_batches)
    chunks_y = torch.chunk(y, micro_batches)
    for mx, my in zip(chunks_x, chunks_y):
        # weight this micro-batch by its share of the full batch so the
        # summed mean-losses equal the full-batch mean loss.
        scale = mx.shape[0] / n
        loss = loss_fn(model(mx), my) * scale
        loss.backward()
    return [p.grad.detach().clone() for p in model.parameters()]


def grads_match(
    a: list[torch.Tensor], b: list[torch.Tensor], atol: float = 1e-6, rtol: float = 1e-5
) -> bool:
    """True if two gradient lists are elementwise close."""
    return len(a) == len(b) and all(
        torch.allclose(ga, gb, atol=atol, rtol=rtol) for ga, gb in zip(a, b)
    )
