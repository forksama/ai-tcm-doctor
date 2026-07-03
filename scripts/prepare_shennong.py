"""
ShenNong_TCM_Dataset cleaning pipeline.

Pipeline (rule-based only, no medical knowledge required):
  1. Load JSONL from data/raw/ChatMed_TCM-v0.2.json
  2. Strip "要求：..." boilerplate tails from queries
  3. Filter refusal responses (short + dominated by refusal phrases)
  4. Exact-dedup on normalized response
  5. MinHash near-dup removal (Jaccard >= 0.85)
  6. Cap frequency of over-represented formulas (default 800/formula)
  7. Emit data/processed/shennong_cleaned.jsonl and a stats report

Usage:
    python scripts/prepare_shennong.py \
        --input data/raw/ChatMed_TCM-v0.2.json \
        --output data/processed/shennong_cleaned.jsonl

Requires: datasketch (`pip install datasketch`)
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from datasketch import MinHash, MinHashLSH
except ImportError:
    sys.stderr.write("Missing datasketch. Run: pip install datasketch\n")
    sys.exit(1)


BOILERPLATE_TAIL_RE = re.compile(r"[\s。.]*要求[:：].*$", re.DOTALL)

# Tier 1: AI self-identification — always a refusal regardless of length.
AI_SELF_ID_PHRASES = (
    "作为一个AI", "作为AI助手", "作为一个人工智能", "作为人工智能",
    "作为语言模型", "作为一个语言模型", "我是一个AI助手",
)

# Tier 2: refusal / deflection markers — filtered when short or when multiple hits.
REFUSAL_MARKERS = (
    # Explicit refusal verbs
    "无法诊断", "无法治疗", "无法进行诊断", "无法给出诊断",
    "无法为您", "不能为您", "无法给您", "不能给您",
    "无法提供", "不能提供", "无法回答", "无法给出",
    "不能推荐", "无法推荐", "无法给出建议",
    # Deflection to human medical professional
    "建议您咨询", "建议咨询", "请咨询", "咨询专业",
    "去医院", "前往医院", "就诊", "尽快就医", "建议就医", "请就医",
    "找专业医生", "找中医师", "找医生",
    # Apology / info-request deflection
    "很抱歉",
    "请您提供", "请提供更多", "需要更多信息", "需要更多的信息",
    "需要更多细节", "需要更多的细节",
)

FORMULA_RE = re.compile(r"[一-龥]{2,6}[丸散汤饮膏丹]")


def strip_boilerplate(query: str) -> str:
    return BOILERPLATE_TAIL_RE.sub("", query).strip()


def is_refusal(response: str) -> bool:
    """Three-tier refusal detection:
    1. AI self-identification ("作为一个AI...") — always refusal.
    2. Two or more refusal markers — likely refusal regardless of length.
    3. One refusal marker AND short response (< 200 chars) — likely refusal.
    """
    if any(p in response for p in AI_SELF_ID_PHRASES):
        return True
    hits = sum(1 for p in REFUSAL_MARKERS if p in response)
    if hits >= 2:
        return True
    if hits >= 1 and len(response) < 200:
        return True
    return False


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", "", text)


def shingles(text: str, k: int = 5) -> set[str]:
    text = normalize_for_dedup(text)
    if len(text) < k:
        return {text}
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def build_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for sh in shingles(text):
        m.update(sh.encode("utf-8"))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/raw/ChatMed_TCM-v0.2.json"))
    ap.add_argument("--output", type=Path, default=Path("data/processed/shennong_cleaned.jsonl"))
    ap.add_argument("--stats", type=Path, default=Path("data/processed/cleaning_stats.json"))
    ap.add_argument("--min-response-len", type=int, default=50)
    ap.add_argument("--minhash-threshold", type=float, default=0.85)
    ap.add_argument("--formula-cap", type=int, default=800,
                    help="Max samples per formula name (frequency balancing).")
    ap.add_argument("--num-perm", type=int, default=128)
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "total_loaded": 0,
        "dropped_too_short": 0,
        "dropped_refusal": 0,
        "dropped_exact_dup": 0,
        "dropped_near_dup": 0,
        "dropped_formula_cap": 0,
        "kept": 0,
    }

    stage1: list[dict] = []
    seen_hashes: set[str] = set()

    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            stats["total_loaded"] += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = obj.get("query", "").strip()
            r = obj.get("response", "").strip()
            if not q or not r:
                continue

            q = strip_boilerplate(q)

            if len(r) < args.min_response_len:
                stats["dropped_too_short"] += 1
                continue
            if is_refusal(r):
                stats["dropped_refusal"] += 1
                continue

            sig = normalize_for_dedup(r)
            if sig in seen_hashes:
                stats["dropped_exact_dup"] += 1
                continue
            seen_hashes.add(sig)

            stage1.append({"query": q, "response": r})

    print(f"[stage1] after boilerplate/refusal/exact-dup: {len(stage1)}")

    # MinHash near-dup
    lsh = MinHashLSH(threshold=args.minhash_threshold, num_perm=args.num_perm)
    keep_mask = [True] * len(stage1)
    minhashes: list[MinHash] = []
    for i, sample in enumerate(stage1):
        m = build_minhash(sample["response"], num_perm=args.num_perm)
        minhashes.append(m)
        key = f"s{i}"
        neighbors = lsh.query(m)
        if neighbors:
            keep_mask[i] = False
            stats["dropped_near_dup"] += 1
        else:
            lsh.insert(key, m)
        if (i + 1) % 10000 == 0:
            print(f"  minhash progress: {i + 1}/{len(stage1)}")

    stage2 = [s for s, keep in zip(stage1, keep_mask) if keep]
    print(f"[stage2] after near-dup removal: {len(stage2)}")

    # Formula frequency cap
    formula_counts: Counter[str] = Counter()
    formula_index: dict[str, list[int]] = defaultdict(list)
    for i, sample in enumerate(stage2):
        formulas = set(FORMULA_RE.findall(sample["response"]))
        for f in formulas:
            formula_counts[f] += 1
            formula_index[f].append(i)

    top_formulas = [f for f, c in formula_counts.items() if c > args.formula_cap]
    print(f"[stage3] {len(top_formulas)} formulas exceed cap {args.formula_cap}")

    drop_set: set[int] = set()
    for f in top_formulas:
        overflow = formula_counts[f] - args.formula_cap
        candidates = [i for i in formula_index[f] if i not in drop_set]
        if len(candidates) <= args.formula_cap:
            continue
        step = max(1, len(candidates) // overflow)
        for k, idx in enumerate(candidates):
            if len(drop_set) - stats["dropped_formula_cap"] >= overflow:
                break
            if k % step == 0:
                drop_set.add(idx)
        stats["dropped_formula_cap"] = len(drop_set)

    final = [s for i, s in enumerate(stage2) if i not in drop_set]
    stats["kept"] = len(final)

    with args.output.open("w", encoding="utf-8") as f:
        for sample in final:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    with args.stats.open("w", encoding="utf-8") as f:
        json.dump({
            "counts": stats,
            "top_formulas_before_cap": formula_counts.most_common(20),
        }, f, ensure_ascii=False, indent=2)

    print("\n=== Cleaning summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"\nOutput: {args.output}")
    print(f"Stats:  {args.stats}")


if __name__ == "__main__":
    main()
