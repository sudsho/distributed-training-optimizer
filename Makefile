.PHONY: smoke test all

# Offline CPU smoke: exercises every optimization, no GPU or cluster needed.
smoke:
	CUDA_VISIBLE_DEVICES="" python scripts/smoke.py

test:
	CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q

all: smoke test
