# distributed-training-optimizer

(Work in progress.)

Sketching a small library for distributed training optimization on top of PyTorch: ZeRO + tensor parallel + pipeline parallel composed cleanly, plus per-rank profiling tools. Inspired by FairScale/DeepSpeed but minimal.

## Plan
- ZeRO stage-3 reference impl
- Pipeline parallel with 1F1B scheduling
- Tensor parallel with column/row split
- Profiler for per-stage time + memory
- Benchmarks vs DeepSpeed on small models

## Status
Just started. Reading the FSDP-2 source, taking notes.
