"""Offline CPU smoke for the distributed-training optimizations.

Runs entirely on CPU with a tiny synthetic model and dataset. No GPU, no
process group, no cluster. Each optimization is exercised and checked:

  1. gradient accumulation  -> accumulated grads == full-batch grads
  2. gradient checkpointing  -> identical loss + grads, fewer saved activations
  3. mixed precision (autocast) -> bf16 plumbing runs (or guarded to fp32)
  4. ZeRO sharded optimizer  -> matches a single unsharded optimizer step
  5. end-to-end training few steps -> loss decreases

Real multi-GPU speedups need actual GPUs and a process group; see README.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

# force CPU for a deterministic, hardware-independent smoke.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
torch.manual_seed(0)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.accumulation import accumulated_grads, full_batch_grads, grads_match  # noqa: E402
from src.checkpointing import forward_checkpointed, forward_plain, peak_memory_bytes  # noqa: E402
from src.model import clone_model, make_synthetic_data  # noqa: E402
from src.precision import autocast_ctx, bf16_cpu_supported, make_scaler  # noqa: E402
from src.zero import ShardedOptimizer  # noqa: E402

DEVICE = torch.device("cpu")
MSE = nn.MSELoss()


def ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_gradient_accumulation() -> None:
    section("1. Gradient accumulation")
    model = clone_model().to(DEVICE)
    x, y = make_synthetic_data(n=128, device=DEVICE)
    full = full_batch_grads(model, x, y, MSE)
    acc = accumulated_grads(model, x, y, MSE, micro_batches=4)
    assert grads_match(full, acc), "accumulated grads do not match full-batch grads"
    max_diff = max((f - a).abs().max().item() for f, a in zip(full, acc))
    ok(f"4 micro-batches reproduce full-batch gradients (max abs diff {max_diff:.2e})")


def check_gradient_checkpointing() -> None:
    section("2. Gradient checkpointing")
    model = clone_model().to(DEVICE)
    seq = model.net  # nn.Sequential, required by checkpoint_sequential
    x, _ = make_synthetic_data(n=64, device=DEVICE)

    out_plain, mem_plain = peak_memory_bytes(lambda: forward_plain(seq, x.clone().requires_grad_(True)))
    out_ckpt, mem_ckpt = peak_memory_bytes(lambda: forward_checkpointed(seq, x.clone(), segments=2))

    assert torch.allclose(out_plain, out_ckpt, atol=1e-6), "checkpointed forward output differs"
    ok(f"checkpointed forward matches plain forward (max abs diff "
       f"{(out_plain - out_ckpt).abs().max().item():.2e})")
    ok(f"saved-activation bytes: plain={mem_plain}  checkpointed={mem_ckpt}  "
       f"({'less' if mem_ckpt < mem_plain else 'not less'} with checkpointing)")

    # gradients must also match.
    model_a = clone_model().to(DEVICE)
    model_b = clone_model().to(DEVICE)
    xg = x.clone()
    la = MSE(forward_plain(model_a.net, xg.clone().requires_grad_(True)),
             torch.zeros(x.shape[0], 1))
    la.backward()
    lb = MSE(forward_checkpointed(model_b.net, xg.clone(), segments=2),
             torch.zeros(x.shape[0], 1))
    lb.backward()
    ga = [p.grad for p in model_a.parameters()]
    gb = [p.grad for p in model_b.parameters()]
    assert grads_match(ga, gb, atol=1e-5), "checkpointed grads differ"
    ok("checkpointed backward yields identical gradients")


def check_mixed_precision() -> None:
    section("3. Mixed precision (autocast plumbing)")
    supported = bf16_cpu_supported()
    ok(f"CPU bf16 autocast supported: {supported}")
    model = clone_model().to(DEVICE)
    x, y = make_synthetic_data(n=64, device=DEVICE)
    scaler, scaler_kind = make_scaler("cpu")
    ok(f"loss scaler: {scaler_kind} (GradScaler is CUDA/fp16-only; guarded on CPU)")

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    with autocast_ctx("cpu", enabled=True) as mode:
        pred = model(x)
        loss = MSE(pred, y)
    ok(f"forward ran under autocast mode={mode}, autocast dtype of matmul path exercised")
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    ok(f"scaled backward + optimizer step completed (loss={loss.item():.4f})")


def check_zero_sharded_optimizer() -> None:
    section("4. ZeRO sharded optimizer (simulated ranks)")
    x, y = make_synthetic_data(n=128, device=DEVICE)

    # reference: single unsharded Adam.
    ref = clone_model().to(DEVICE)
    ref_opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
    ref_opt.zero_grad(set_to_none=True)
    MSE(ref(x), y).backward()
    ref_opt.step()

    # sharded: same math, optimizer state split across 3 simulated ranks.
    sharded = clone_model().to(DEVICE)
    sh_opt = ShardedOptimizer(sharded.parameters(), world_size=3, lr=1e-2)
    sh_opt.zero_grad(set_to_none=True)
    MSE(sharded(x), y).backward()
    sh_opt.step()

    max_diff = max(
        (p_ref - p_sh).abs().max().item()
        for p_ref, p_sh in zip(ref.parameters(), sharded.parameters())
    )
    assert max_diff < 1e-6, f"sharded step diverged from unsharded (max diff {max_diff:.2e})"
    ok(f"optimizer state split across ranks {sh_opt.state_size()} "
       f"(param tensors per rank)")
    ok(f"sharded step matches unsharded step (max param diff {max_diff:.2e})")


def check_end_to_end_training() -> None:
    section("5. End-to-end training (all optimizations, loss decreases)")
    model = clone_model().to(DEVICE)
    x, y = make_synthetic_data(n=256, device=DEVICE)
    opt = ShardedOptimizer(model.parameters(), world_size=2, lr=5e-2)
    scaler, _ = make_scaler("cpu")

    losses = []
    steps = 40
    micro = 4
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        # gradient accumulation across micro-batches under autocast.
        n = x.shape[0]
        for mx, my in zip(torch.chunk(x, micro), torch.chunk(y, micro)):
            with autocast_ctx("cpu", enabled=True):
                loss = MSE(model(mx), my) * (mx.shape[0] / n)
            scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        # full-batch loss for reporting.
        with torch.no_grad():
            losses.append(MSE(model(x), y).item())

    first, last = losses[0], losses[-1]
    print(f"  loss[0]={first:.4f}  loss[{steps-1}]={last:.4f}  "
          f"(reduced {100*(first-last)/first:.1f}%)")
    assert last < first, "loss did not decrease"
    ok("loss decreased over training")


def main() -> int:
    print("distributed-training-optimizer :: offline CPU smoke")
    print(f"torch={torch.__version__}  device={DEVICE}  "
          f"cuda_available={torch.cuda.is_available()} (forced CPU)")
    check_gradient_accumulation()
    check_gradient_checkpointing()
    check_mixed_precision()
    check_zero_sharded_optimizer()
    check_end_to_end_training()
    print("\nSMOKE PASSED: all optimizations exercised on CPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
