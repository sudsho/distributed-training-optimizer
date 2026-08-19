"""Offline CPU tests for each distributed-training optimization."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.accumulation import accumulated_grads, full_batch_grads, grads_match
from src.checkpointing import forward_checkpointed, forward_plain, peak_memory_bytes
from src.model import clone_model, make_synthetic_data
from src.precision import autocast_ctx, bf16_cpu_supported, make_scaler
from src.zero import ShardedOptimizer

MSE = nn.MSELoss()


def test_gradient_accumulation_matches_full_batch():
    model = clone_model()
    x, y = make_synthetic_data(n=120)
    full = full_batch_grads(model, x, y, MSE)
    for k in (2, 3, 5):
        acc = accumulated_grads(model, x, y, MSE, micro_batches=k)
        assert grads_match(full, acc), f"mismatch at micro_batches={k}"


def test_gradient_checkpointing_same_output():
    model = clone_model()
    x, _ = make_synthetic_data(n=64)
    out_plain = forward_plain(model.net, x.clone().requires_grad_(True))
    out_ckpt = forward_checkpointed(model.net, x.clone(), segments=2)
    assert torch.allclose(out_plain, out_ckpt, atol=1e-6)


def test_gradient_checkpointing_same_grads_and_less_memory():
    a, b = clone_model(), clone_model()
    x, _ = make_synthetic_data(n=64)
    tgt = torch.zeros(64, 1)

    out_plain, mem_plain = peak_memory_bytes(
        lambda: forward_plain(a.net, x.clone().requires_grad_(True))
    )
    out_ckpt, mem_ckpt = peak_memory_bytes(
        lambda: forward_checkpointed(b.net, x.clone(), segments=2)
    )
    MSE(out_plain, tgt).backward()
    MSE(out_ckpt, tgt).backward()

    ga = [p.grad for p in a.parameters()]
    gb = [p.grad for p in b.parameters()]
    assert grads_match(ga, gb, atol=1e-5)
    assert mem_ckpt < mem_plain


def test_mixed_precision_autocast_runs():
    model = clone_model()
    x, y = make_synthetic_data(n=64)
    scaler, kind = make_scaler("cpu")
    assert kind in {"noop-cpu", "noop-fallback"}
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    with autocast_ctx("cpu", enabled=True) as mode:
        loss = MSE(model(x), y)
    assert mode in {"bf16", "fp32"}
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    assert torch.isfinite(loss)


def test_bf16_probe_returns_bool():
    assert isinstance(bf16_cpu_supported(), bool)


def test_sharded_optimizer_matches_unsharded():
    x, y = make_synthetic_data(n=128)

    ref = clone_model()
    ref_opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
    ref_opt.zero_grad(set_to_none=True)
    MSE(ref(x), y).backward()
    ref_opt.step()

    for world_size in (1, 2, 3, 4):
        sh = clone_model()
        sh_opt = ShardedOptimizer(sh.parameters(), world_size=world_size, lr=1e-2)
        sh_opt.zero_grad(set_to_none=True)
        MSE(sh(x), y).backward()
        sh_opt.step()
        max_diff = max(
            (p - q).abs().max().item()
            for p, q in zip(ref.parameters(), sh.parameters())
        )
        assert max_diff < 1e-6, f"world_size={world_size} diverged: {max_diff}"


def test_sharded_optimizer_partition_covers_all_params():
    model = clone_model()
    n_params = len(list(model.parameters()))
    sh = ShardedOptimizer(model.parameters(), world_size=3)
    assert sum(sh.state_size()) == n_params


def test_training_loss_decreases():
    model = clone_model()
    x, y = make_synthetic_data(n=256)
    opt = ShardedOptimizer(model.parameters(), world_size=2, lr=5e-2)
    scaler, _ = make_scaler("cpu")

    def full_loss():
        with torch.no_grad():
            return MSE(model(x), y).item()

    first = full_loss()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        n = x.shape[0]
        for mx, my in zip(torch.chunk(x, 4), torch.chunk(y, 4)):
            with autocast_ctx("cpu", enabled=True):
                loss = MSE(model(mx), my) * (mx.shape[0] / n)
            scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    assert full_loss() < first
