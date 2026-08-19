"""Gradient (activation) checkpointing.

Instead of storing every intermediate activation for the backward pass,
checkpointing stores only the inputs to a block and recomputes the forward
pass during backward. This trades compute for memory. The recomputation is
numerically identical, so both loss and gradients match the non-checkpointed
run. The helpers below let a smoke test assert that equivalence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint_sequential


def forward_plain(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    return model(x)


def forward_checkpointed(model: nn.Sequential, x: torch.Tensor, segments: int = 2) -> torch.Tensor:
    """Forward pass with activation checkpointing over ``segments`` chunks.

    ``use_reentrant=False`` is the non-legacy autograd path and works even
    when the input does not require grad.
    """
    # checkpoint needs an input that requires grad to trigger recompute on CPU.
    if not x.requires_grad:
        x = x.detach().requires_grad_(True)
    return checkpoint_sequential(model, segments, x, use_reentrant=False)


def peak_memory_bytes(fn) -> tuple[torch.Tensor, int]:
    """Run ``fn`` and estimate peak CPU allocation via a lightweight probe.

    True CPU peak-memory tracking is not exposed by torch the way
    ``torch.cuda.max_memory_allocated`` is, so on CPU we count the total
    bytes of saved tensors as a proxy. Returns (result, bytes).
    """
    saved: list[int] = []

    def pack(t: torch.Tensor):
        saved.append(t.numel() * t.element_size())
        return t

    def unpack(t: torch.Tensor):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = fn()
    return out, sum(saved)
