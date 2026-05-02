"""Reference ZeRO stage-3 (TODO).

Notes:
- shard params across ranks
- gather full param before forward, free after backward
- gather grad before optimizer step
"""
import torch  # noqa: F401
