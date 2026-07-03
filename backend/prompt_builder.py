"""Build LLM chat prompt from structured six-step consultation input.

Payload format (from frontend):
  {
    "chief_complaint": {"value": "insomnia", "label": "失眠 / 多梦"},
    "custom_complaint": "",                # only if chief_complaint.value == "other"
    "basic_profile": {"gender": "女", "age_range": "30-50", "body_type": "偏瘦", "duration": "近一月"},
    "inspection":    {"tongue_color": "淡红（正常）", "coating": "薄白", "shape": "瘦薄"},
    "palpation":     {"limb_temp": "偏凉", "cold_heat": "怕冷多", "energy": "一直疲劳"},
    "inquiry":       {<dynamic fields based on chief_complaint>}
  }

Reuses SYSTEM_PROMPT + 3 few-shot examples from scripts/run_infer.py (DRY).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_infer import (  # noqa: E402
    SYSTEM_PROMPT,
    FEW_SHOT_USER,
    FEW_SHOT_ASSISTANT,
    FEW_SHOT_USER_EMERGENCY,
    FEW_SHOT_ASSISTANT_EMERGENCY,
    FEW_SHOT_USER_EMERGENCY_2,
    FEW_SHOT_ASSISTANT_EMERGENCY_2,
)


def _flatten_field(value: Any) -> str:
    """Turn any answer value into a display string."""
    if isinstance(value, dict):
        # {value, label} pair — prefer label
        return str(value.get("label") or value.get("value") or "")
    if isinstance(value, list):
        return " / ".join(_flatten_field(v) for v in value if v)
    return str(value) if value is not None else ""


def structured_to_user_message(payload: dict[str, Any]) -> str:
    """Compact natural-language summary of the four-diagnostic input."""
    parts: list[str] = []

    # 主诉
    cc = payload.get("chief_complaint")
    cc_str = _flatten_field(cc)
    if payload.get("custom_complaint"):
        cc_str = f"{cc_str}（{payload['custom_complaint']}）" if cc_str else payload["custom_complaint"]
    if cc_str:
        parts.append(f"主诉={cc_str}")

    # 基础画像
    prof = payload.get("basic_profile") or {}
    prof_bits = [_flatten_field(v) for v in prof.values() if v]
    if prof_bits:
        parts.append("画像: " + " / ".join(prof_bits))

    # 舌象
    ins = payload.get("inspection") or {}
    ins_bits = []
    for k, prefix in [("tongue_color", "舌色"), ("coating", "苔"), ("shape", "舌形")]:
        v = _flatten_field(ins.get(k))
        if v:
            ins_bits.append(f"{prefix}={v}")
    if ins_bits:
        parts.append("舌象: " + " / ".join(ins_bits))

    # 切诊
    palp = payload.get("palpation") or {}
    palp_bits = [_flatten_field(v) for v in palp.values() if v]
    if palp_bits:
        parts.append("切诊: " + " / ".join(palp_bits))

    # 十问
    inq = payload.get("inquiry") or {}
    inq_bits = [_flatten_field(v) for v in inq.values() if v]
    if inq_bits:
        parts.append("问诊: " + " / ".join(inq_bits))

    return "; ".join(parts) if parts else "（无有效输入）"


def build_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Full Qwen chat messages list: system + 3 few-shots + real user turn."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_USER},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
        {"role": "user", "content": FEW_SHOT_USER_EMERGENCY},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT_EMERGENCY},
        {"role": "user", "content": FEW_SHOT_USER_EMERGENCY_2},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT_EMERGENCY_2},
        {"role": "user", "content": structured_to_user_message(payload)},
    ]
