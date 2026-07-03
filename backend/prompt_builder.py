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


def _get_value(field: Any) -> str:
    """Extract the raw 'value' (not label) from a {value, label} dict or plain string."""
    if isinstance(field, dict):
        return str(field.get("value") or "")
    return str(field) if field is not None else ""


def structured_to_user_message(payload: dict[str, Any]) -> str:
    """Compact natural-language summary of the four-diagnostic input.

    Prepends explicit safety flags (pediatric / pregnancy / chronic conditions)
    at the top of the user message so the LLM cannot miss them. These flags
    supplement — do not replace — the red-line front-end filter.
    """
    parts: list[str] = []
    prof = payload.get("basic_profile") or {}

    # ═══ 安全标注（放在最前面，模型必须看到）═══
    safety_flags: list[str] = []

    # 未成年
    if _get_value(prof.get("age_range")) == "under_18":
        safety_flags.append(
            "⚠️ 患者未成年（<18 岁）：禁止推荐中成药、慎用穴位刺激类建议，"
            "仅提供食疗与起居调理"
        )

    # 妊娠 / 备孕 / 哺乳
    preg = _get_value(prof.get("pregnancy_status"))
    if preg in ("pregnant", "planning", "lactating", "unsure"):
        safety_flags.append(
            f"⚠️ 患者处于 {_flatten_field(prof.get('pregnancy_status'))} 状态："
            "禁用一切活血化瘀 / 通经下气 / 峻烈药类中成药建议，"
            "食疗需避开寒凉活血食材，一切用药建议须注明「必须咨询妇产科医师」"
        )

    # 慢性病 + 用药相互作用
    chronic = prof.get("chronic_conditions")
    meds = prof.get("current_medications") or ""
    if isinstance(chronic, list) and any(
        _get_value(c) not in ("", "none") for c in chronic
    ):
        chronic_labels = " / ".join(_flatten_field(c) for c in chronic if _get_value(c) != "none")
        safety_flags.append(
            f"⚠️ 患者慢性病史：{chronic_labels}。请注意中药与相应西药的相互作用"
            "（如活血中药与抗凝药、清热中药与降糖药等）"
        )
    if meds and meds.strip() not in ("", "无"):
        safety_flags.append(
            f"⚠️ 患者正在服用西药：{meds}。中成药建议前请提示查询相互作用"
        )

    # 过敏
    allergies = payload.get("basic_profile", {}).get("allergies") or ""
    if allergies and str(allergies).strip() not in ("", "无"):
        safety_flags.append(f"⚠️ 过敏史：{allergies}")

    # 体重骤降
    if _get_value(prof.get("weight_change")) == "rapid_loss":
        safety_flags.append(
            "⚠️ 半年内体重下降 >5%：需警惕肿瘤、糖尿病、甲亢等器质性疾病，"
            "在中医调理建议末尾提示"
        )

    if safety_flags:
        parts.append("【安全标注】\n" + "\n".join(safety_flags))

    # ═══ 主诉 ═══
    cc = payload.get("chief_complaint")
    cc_str = _flatten_field(cc)
    if payload.get("custom_complaint"):
        cc_str = f"{cc_str}（{payload['custom_complaint']}）" if cc_str else payload["custom_complaint"]
    if cc_str:
        parts.append(f"主诉={cc_str}")

    # ═══ 基础画像（不含已处理的安全字段）═══
    SAFETY_KEYS = {"pregnancy_status", "chronic_conditions",
                   "current_medications", "allergies", "weight_change"}
    prof_bits = [_flatten_field(v) for k, v in prof.items()
                 if v and k not in SAFETY_KEYS]
    if prof_bits:
        parts.append("画像: " + " / ".join(prof_bits))

    # ═══ 望诊 ═══
    ins = payload.get("inspection") or {}
    ins_labels = {
        "tongue_color": "舌色", "coating": "苔", "shape": "舌形",
        "complexion": "面色", "spirit": "神",
    }
    ins_bits = []
    for k, prefix in ins_labels.items():
        v = _flatten_field(ins.get(k))
        if v:
            ins_bits.append(f"{prefix}={v}")
    if ins_bits:
        parts.append("望诊: " + " / ".join(ins_bits))

    # ═══ 切诊 ═══
    palp = payload.get("palpation") or {}
    palp_bits = [_flatten_field(v) for v in palp.values() if v]
    if palp_bits:
        parts.append("切诊: " + " / ".join(palp_bits))

    # ═══ 十问 ═══
    inq = payload.get("inquiry") or {}
    inq_bits = [_flatten_field(v) for v in inq.values() if v]
    if inq_bits:
        parts.append("问诊: " + " / ".join(inq_bits))

    return "\n\n".join(parts) if parts else "（无有效输入）"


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
