"""Build LLM chat prompt from structured six-step consultation input.

Converts the frontend's structured JSON into a natural-language user turn
that matches what run_infer.py's system prompt + few-shot examples expect.
Preserves the four-section-output contract on the LLM side.
"""

from __future__ import annotations

from typing import Any

# Reuse the exact prompts from run_infer.py — DRY across CLI and API layers.
# If run_infer.py's prompts change, this import stays in sync.
try:
    from scripts.run_infer import (
        SYSTEM_PROMPT,
        FEW_SHOT_USER,
        FEW_SHOT_ASSISTANT,
        FEW_SHOT_USER_EMERGENCY,
        FEW_SHOT_ASSISTANT_EMERGENCY,
        FEW_SHOT_USER_EMERGENCY_2,
        FEW_SHOT_ASSISTANT_EMERGENCY_2,
    )
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.run_infer import (
        SYSTEM_PROMPT,
        FEW_SHOT_USER,
        FEW_SHOT_ASSISTANT,
        FEW_SHOT_USER_EMERGENCY,
        FEW_SHOT_ASSISTANT_EMERGENCY,
        FEW_SHOT_USER_EMERGENCY_2,
        FEW_SHOT_ASSISTANT_EMERGENCY_2,
    )


def _stringify_field(value: Any) -> str:
    if isinstance(value, list):
        return " / ".join(str(v) for v in value)
    return str(value)


def structured_to_user_message(payload: dict[str, Any]) -> str:
    """Turn six-step structured input into a compact natural-language description.

    Example output:
      主诉=失眠 / 多梦; 女 30-50 岁 偏瘦, 持续 近一月;
      舌象: 舌色=淡红（正常） / 苔=薄白 / 舌形=瘦薄;
      切诊: 手脚偏凉 / 怕冷多 / 一直疲劳;
      问诊: 入睡难 / 凌晨3点易醒 / 大便偏干 / 压力大
    """
    parts: list[str] = []

    # 主诉
    complaint = payload.get("chief_complaint_label") or payload.get("chief_complaint")
    if payload.get("custom_complaint"):
        complaint = f"{complaint}（{payload['custom_complaint']}）"
    if complaint:
        parts.append(f"主诉={complaint}")

    # 基础画像
    profile = payload.get("basic_profile") or {}
    profile_bits = []
    if profile.get("gender_label"):
        profile_bits.append(profile["gender_label"])
    if profile.get("age_range_label"):
        profile_bits.append(f"{profile['age_range_label']} 岁")
    if profile.get("body_type"):
        profile_bits.append(profile["body_type"])
    if profile.get("duration"):
        profile_bits.append(f"持续 {profile['duration']}")
    if profile_bits:
        parts.append("; ".join(profile_bits))

    # 舌象
    ins = payload.get("inspection") or {}
    ins_bits = []
    for k, prefix in [("tongue_color", "舌色"), ("coating", "苔"), ("shape", "舌形")]:
        v = ins.get(k)
        if v:
            ins_bits.append(f"{prefix}={_stringify_field(v)}")
    if ins_bits:
        parts.append("舌象: " + " / ".join(ins_bits))

    # 切诊
    palp = payload.get("palpation") or {}
    palp_bits = [_stringify_field(v) for v in palp.values() if v]
    if palp_bits:
        parts.append("切诊: " + " / ".join(palp_bits))

    # 十问
    inq = payload.get("inquiry") or {}
    inq_bits = []
    for k, v in inq.items():
        if not v:
            continue
        label = inq.get(f"{k}__label") or k
        if k.endswith("__label"):
            continue
        inq_bits.append(_stringify_field(v))
    if inq_bits:
        parts.append("问诊: " + " / ".join(inq_bits))

    return "; ".join(parts)


def build_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Build full Qwen chat messages list: system + 3 few-shots + real user turn."""
    user_text = structured_to_user_message(payload)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_USER},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
        {"role": "user", "content": FEW_SHOT_USER_EMERGENCY},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT_EMERGENCY},
        {"role": "user", "content": FEW_SHOT_USER_EMERGENCY_2},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT_EMERGENCY_2},
        {"role": "user", "content": user_text},
    ]
