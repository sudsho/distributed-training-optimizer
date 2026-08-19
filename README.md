# distributed-training-optimizer

Minimal, readable implementations of the training-time optimizations that make
large-model training fit and go faster: gradient accumulation, activation
(gradient) checkpointing, mixed precision, and a ZeRO-style sharded optimizer.
Inspired by FairScale / DeepSpeed / FSDP, but small enough to read in one
sitting and verify on a laptop.

Every optimization ships with an offline CPU smoke that proves it is correct,
not just that it runs:

- **Gradient accumulation** reproduces the exact gradients of a full-batch step.
- **Gradient checkpointing** yields identical loss and gradients while saving fewer activations.
- **Mixed precision** exercises the `torch.autocast` plumbing (bf16 on CPU), with the CUDA-only `GradScaler` guarded behind a no-op stand-in.
- **ZeRO sharded optimizer** splits optimizer state across simulated ranks and produces a step identical to a single unsharded optimizer.

## Quick start (runs offline)

No GPU, no cluster, no network. CPU only.

```
CUDA_VISIBLE_DEVICES="" python scripts/smoke.py
```

or, with make:

```
make smoke
```

Real output:

```
distributed-training-optimizer :: offline CPU smoke
torch=2.5.1+cu121  device=cpu  cuda_available=True (forced CPU)

=== 1. Gradient accumulation ===
  [OK] 4 micro-batches reproduce full-batch gradients (max abs diff 4.47e-08)

=== 2. Gradient checkpointing ===
  [OK] checkpointed forward matches plain forward (max abs diff 0.00e+00)
  [OK] saved-activation bytes: plain=63616  checkpointed=41088  (less with checkpointing)
  [OK] checkpointed backward yields identical gradients

=== 3. Mixed precision (autocast plumbing) ===
  [OK] CPU bf16 autocast supported: True
  [OK] loss scaler: noop-cpu (GradScaler is CUDA/fp16-only; guarded on CPU)
  [OK] forward ran under autocast mode=bf16, autocast dtype of matmul path exercised
  [OK] scaled backward + optimizer step completed (loss=15.4958)

=== 4. ZeRO sharded optimizer (simulated ranks) ===
  [OK] optimizer state split across ranks [3, 3, 2] (param tensors per rank)
  [OK] sharded step matches unsharded step (max param diff 0.00e+00)

=== 5. End-to-end training (all optimizations, loss decreases) ===
  loss[0]=12.8442  loss[39]=0.0655  (reduced 99.5%)
  [OK] loss decreased over training

SMOKE PASSED: all optimizations exercised on CPU.
```

## Tests

```
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q
```

Real output:

```
........                                                                 [100%]
8 passed in 5.10s
```

## Layout

```
src/model.py          tiny synthetic MLP + deterministic data
src/accumulation.py   gradient accumulation + full-batch equivalence check
src/checkpointing.py  activation checkpointing + saved-activation accounting
src/precision.py      autocast context + guarded (no-op) loss scaler
src/zero.py           simulated ZeRO stage-1 sharded optimizer
scripts/smoke.py      the offline CPU smoke
tests/                pytest coverage for each optimization
```

## What needs real hardware

The offline smoke proves the math and the plumbing on CPU. It does not and
cannot show the actual wins, which require real hardware:

- **Real speedups** need GPUs. Mixed precision and checkpointing trade correctly here, but the wall-clock and memory gains show up on Tensor-Core GPUs, not CPU.
- **fp16 + GradScaler** is a CUDA-only path. On CPU we use bf16 (no scaler needed) and substitute a no-op scaler so the training loop is identical to the GPU path.
- **Real ZeRO** partitions state, gradients and parameters across GPU ranks over NCCL with a live process group (DeepSpeed / FSDP). This repo simulates the partition inside one process to prove the update is unchanged; the cross-rank reduce-scatter / all-gather and the memory savings across devices need multiple GPUs.

## Status

Offline-verified on CPU. The multi-GPU distributed paths are stubbed / simulated
and documented as such above.
