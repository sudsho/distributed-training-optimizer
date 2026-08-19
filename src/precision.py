"""Mixed precision plumbing.

On GPU, mixed precision means running the forward/backward in bf16/fp16 under
``torch.autocast`` and (for fp16) scaling the loss with a ``GradScaler`` to
avoid underflow. The GradScaler machinery is CUDA-only, so on CPU we exercise
the autocast plumbing with bf16 (which needs no scaler) and provide a guarded
no-op scaler so the same training code path runs everywhere.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch


def bf16_cpu_supported() -> bool:
    """Whether CPU bf16 autocast is usable in this torch build."""
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _ = torch.randn(2, 2) @ torch.randn(2, 2)
        return True
    except (RuntimeError, AttributeError):
        return False


@contextmanager
def autocast_ctx(device_type: str = "cpu", enabled: bool = True):
    """Autocast context that degrades to a no-op if bf16 is unsupported."""
    if enabled and device_type == "cpu" and bf16_cpu_supported():
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            yield "bf16"
    elif enabled and device_type == "cuda" and torch.cuda.is_available():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            yield "fp16"
    else:
        with nullcontext():
            yield "fp32"


class NoOpScaler:
    """Stand-in for ``torch.cuda.amp.GradScaler`` on CPU / bf16.

    A real GradScaler is only needed for fp16 on CUDA, where gradients can
    underflow. bf16 has fp32's exponent range and needs no scaling, so on CPU
    the scaler is a transparent pass-through. This keeps the training loop
    identical to the GPU fp16 path.
    """

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def unscale_(self, optimizer):
        pass


def make_scaler(device_type: str = "cpu"):
    """Return a real GradScaler on CUDA/fp16, else a guarded no-op scaler."""
    if device_type == "cuda" and torch.cuda.is_available():
        try:
            return torch.cuda.amp.GradScaler(), "cuda-gradscaler"
        except Exception:
            return NoOpScaler(), "noop-fallback"
    return NoOpScaler(), "noop-cpu"
