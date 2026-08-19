"""distributed-training-optimizer."""
__version__ = "0.0.1"

from src.accumulation import accumulated_grads, full_batch_grads, grads_match
from src.checkpointing import forward_checkpointed, forward_plain, peak_memory_bytes
from src.model import TinyMLP, clone_model, make_synthetic_data
from src.precision import NoOpScaler, autocast_ctx, bf16_cpu_supported, make_scaler
from src.zero import ShardedOptimizer

__all__ = [
    "__version__",
    "accumulated_grads",
    "full_batch_grads",
    "grads_match",
    "forward_checkpointed",
    "forward_plain",
    "peak_memory_bytes",
    "TinyMLP",
    "clone_model",
    "make_synthetic_data",
    "NoOpScaler",
    "autocast_ctx",
    "bf16_cpu_supported",
    "make_scaler",
    "ShardedOptimizer",
]
