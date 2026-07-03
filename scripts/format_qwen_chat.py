"""
Wrap cleaned ShenNong samples in Qwen chat template format for MLX-LM LoRA training.

Output format (per MLX-LM chat spec, one JSON object per line):
    {"messages": [
        {"role": "system",    "content": "<system prompt>"},
        {"role": "user",      "content": "<query>"},
        {"role": "assistant", "content": "<response>"}
    ]}

Splits input into train.jsonl / valid.jsonl (default 98/2). MLX-LM's LoRA trainer
picks these up automatically when `--data data/processed` is passed.

The lightweight system prompt is intentional: we want the model to learn to
attend to system prompts during LoRA, so at inference we can swap in the
stricter four-section diagnosis prompt and the model still follows format.

Usage:
    python scripts/format_qwen_chat.py \
        --input data/processed/shennong_cleaned.jsonl \
        --output-dir data/processed
"""

import argparse
import json
import random
from pathlib import Path


DEFAULT_SYSTEM_PROMPT = (
    "你是一位中医辨证助手。请根据用户描述的症状，"
    "结合中医理论（四诊八纲、脏腑辨证、气血津液），"
    "分析可能的证候与病机，并给出中医调理建议。"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path,
                    default=Path("data/processed/shennong_cleaned.jsonl"))
    ap.add_argument("--output-dir", type=Path,
                    default=Path("data/processed"))
    ap.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--valid-ratio", type=float, default=0.02,
                    help="Fraction held out as valid set (default 2%%).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-chars", type=int, default=3000,
                    help="Drop samples whose total char length exceeds this. "
                         "Qwen3 handles 32k+ tokens, but very long samples slow training.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict] = []
    dropped_too_long = 0
    total_chars = 0

    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q = obj["query"].strip()
            r = obj["response"].strip()
            total_len = len(q) + len(r)
            if total_len > args.max_chars:
                dropped_too_long += 1
                continue
            total_chars += total_len
            samples.append({
                "messages": [
                    {"role": "system", "content": args.system_prompt},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": r},
                ]
            })

    random.seed(args.seed)
    random.shuffle(samples)

    n_valid = max(1, int(len(samples) * args.valid_ratio))
    valid = samples[:n_valid]
    train = samples[n_valid:]

    train_path = args.output_dir / "train.jsonl"
    valid_path = args.output_dir / "valid.jsonl"

    for path, split in ((train_path, train), (valid_path, valid)):
        with path.open("w", encoding="utf-8") as f:
            for s in split:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"System prompt ({len(args.system_prompt)} chars): {args.system_prompt}")
    print()
    print(f"Input samples:       {len(samples) + dropped_too_long}")
    print(f"Dropped (too long):  {dropped_too_long}")
    print(f"After length filter: {len(samples)}")
    print()
    print(f"Train: {len(train):>6d} → {train_path}")
    print(f"Valid: {len(valid):>6d} → {valid_path}")
    print()
    avg_len = total_chars / max(len(samples), 1)
    print(f"Avg total chars per sample (q+r): {avg_len:.0f}")


if __name__ == "__main__":
    main()
