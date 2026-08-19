"""ZeRO-style sharded optimizer, simulated in a single CPU process.

Real ZeRO (DeepSpeed / FSDP) partitions optimizer state, gradients and
parameters across GPU ranks connected by NCCL, so no single rank holds the
whole optimizer state. That needs multiple GPUs and a process group and
cannot run in this offline smoke.

What we CAN do offline is prove the math: ZeRO stage-1 only changes *where*
the optimizer state lives, not the update it computes. So we simulate a set
of ranks inside one process by partitioning the parameters, giving each
simulated rank its own optimizer over just its shard, and stepping them all.
Because the parameters are shared tensors updated in place, the "all-gather"
of updated parameters is implicit. The result is identical to a single
optimizer stepping every parameter, which the smoke asserts.
"""
from __future__ import annotations

from typing import Iterable

import torch


def _round_robin_partition(params: list[torch.nn.Parameter], world_size: int) -> list[list[int]]:
    """Assign parameter indices to ranks round-robin (a simple ZeRO layout)."""
    shards: list[list[int]] = [[] for _ in range(world_size)]
    for i, _ in enumerate(params):
        shards[i % world_size].append(i)
    return shards


class ShardedOptimizer:
    """Simulated ZeRO stage-1 optimizer over ``world_size`` in-process ranks.

    Each simulated rank owns a disjoint subset of the parameters and holds
    the optimizer state (Adam moments) for only that subset, which is the
    memory win ZeRO delivers. Stepping every rank updates all parameters.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        world_size: int = 2,
        lr: float = 1e-2,
        optim_cls=torch.optim.Adam,
    ):
        self.params = [p for p in params if p.requires_grad]
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.world_size = world_size
        self.shards = _round_robin_partition(self.params, world_size)
        # one optimizer per simulated rank, over that rank's shard only.
        self.rank_optimizers = [
            optim_cls([self.params[i] for i in shard], lr=lr)
            for shard in self.shards
            if shard
        ]

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.rank_optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        # in real ZeRO each rank reduce-scatters grads, steps its shard, then
        # all-gathers params. Here the tensors are shared, so stepping each
        # rank's optimizer is enough; the gather is implicit.
        for opt in self.rank_optimizers:
            opt.step()

    def state_size(self) -> list[int]:
        """Number of parameter tensors whose optimizer state each rank holds."""
        return [len(shard) for shard in self.shards]
