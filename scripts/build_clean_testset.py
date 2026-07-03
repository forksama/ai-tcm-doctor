"""
Build a truly held-out test.jsonl from train.jsonl samples the training loop
never touched.

Reproduces MLX-LM's iterate_batches (mlx_lm/tuner/trainer.py) deterministic
sampling to identify which train.jsonl samples were consumed in the first N
iters, then samples the unseen complement.

Under our config (iters=4000, batch_size=2, grad_accum=4), the trainer consumes
4000 batches × 2 samples = 8,000 samples total (grad_accum only affects when
the optimizer updates; the iterate_batches loop still yields one batch per iter).

So 64,640 - ~8,000 = ~56,640 samples in train.jsonl were never seen — plenty
for a clean 500-sample test.jsonl.

Reproduces the exact iteration:
  1. Tokenize each sample (chat template applied), get length
  2. Sort indices by length
  3. Group into batches of size 2 → 32,320 batches
  4. np.random.seed(42) → np.random.permutation → first 4000 batches are "seen"
  5. Complement = unseen indices; sample 500

Usage:
    python scripts/build_clean_testset.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

# Match configs/lora.yaml exactly
SEED = 42
BATCH_SIZE = 2
ITERS = 4000
MODEL_DIR = "models/base/Qwen3-8B-4bit"
TRAIN_FILE = Path("data/processed/train.jsonl")
TEST_FILE = Path("data/processed/test.jsonl")
TEST_SIZE = 500
TEST_SEED = 12345  # different from training seed


def main() -> None:
    print("Loading tokenizer...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    print("Loading train.jsonl...", file=sys.stderr)
    samples = []
    with TRAIN_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    n = len(samples)
    print(f"  Loaded {n} samples", file=sys.stderr)

    print("Tokenizing to compute lengths (matches MLX-LM's dataset[idx][0])...",
          file=sys.stderr)
    lengths = []
    for i, s in enumerate(samples):
        # apply_chat_template(tokenize=True) returns a BatchEncoding wrapper
        # that has len==2 (input_ids + attention_mask). Use tokenize=False +
        # encode to get a proper token id list matching what MLX-LM sees.
        text = tokenizer.apply_chat_template(
            s["messages"], tokenize=False, add_generation_prompt=False,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(ids))
        if (i + 1) % 10000 == 0:
            print(f"  {i+1}/{n}", file=sys.stderr)

    # Reproduce MLX-LM iterate_batches ordering
    idx_sorted = sorted(range(n), key=lambda i: lengths[i])
    # Group into batches of BATCH_SIZE (drop tail if not divisible)
    n_batches = (n - BATCH_SIZE + 1 + BATCH_SIZE - 1) // BATCH_SIZE
    batch_idx = [
        idx_sorted[i : i + BATCH_SIZE]
        for i in range(0, n - BATCH_SIZE + 1, BATCH_SIZE)
    ]
    print(f"  Total batches: {len(batch_idx)}", file=sys.stderr)

    # Simulate the shuffle
    np.random.seed(SEED)
    permutation = np.random.permutation(len(batch_idx))
    seen_batch_positions = permutation[:ITERS]

    seen_sample_indices = set()
    for b in seen_batch_positions:
        for i in batch_idx[b]:
            seen_sample_indices.add(i)

    n_seen = len(seen_sample_indices)
    n_unseen = n - n_seen
    print(f"  Seen samples: {n_seen} ({n_seen/n*100:.1f}%)", file=sys.stderr)
    print(f"  Unseen samples: {n_unseen} ({n_unseen/n*100:.1f}%)", file=sys.stderr)

    # Sample TEST_SIZE from unseen with a fresh seed
    unseen_indices = [i for i in range(n) if i not in seen_sample_indices]
    rng = np.random.default_rng(TEST_SEED)
    test_indices = rng.choice(len(unseen_indices), size=TEST_SIZE, replace=False)
    test_sample_indices = [unseen_indices[i] for i in test_indices]

    print(f"Writing {TEST_SIZE} samples to {TEST_FILE}...", file=sys.stderr)
    with TEST_FILE.open("w", encoding="utf-8") as f:
        for i in test_sample_indices:
            f.write(json.dumps(samples[i], ensure_ascii=False) + "\n")

    # Report
    test_lens = [lengths[i] for i in test_sample_indices]
    test_lens.sort()
    print()
    print(f"Test set: {TEST_SIZE} samples, all guaranteed unseen by adapter")
    print(f"Token length distribution:")
    print(f"  min: {test_lens[0]}")
    print(f"  p50: {test_lens[TEST_SIZE // 2]}")
    print(f"  p90: {test_lens[int(TEST_SIZE * 0.9)]}")
    print(f"  max: {test_lens[-1]}")


if __name__ == "__main__":
    main()
