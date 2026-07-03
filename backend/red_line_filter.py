"""Red-line keyword filter — the primary safety layer.

Scans all string values in the structured consultation input for emergency
indicators. If any keyword or regex hits, the API returns the emergency page
WITHOUT ever invoking the LLM. This is more reliable than prompt-only defense
(see .claude/memory/project_safety_gap.md for why).
"""

from __future__ import annotations

import re
from typing import Any

from .config_loader import load_red_lines


def _walk_strings(obj: Any) -> list[str]:
    """Recursively collect all string values from a nested dict/list."""
    strings: list[str] = []
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings.extend(_walk_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            strings.extend(_walk_strings(v))
    return strings


def scan(user_input: dict[str, Any]) -> dict[str, str] | None:
    """Scan input against red-line keywords/regexes.

    Returns:
        None if no red-line matched (safe to proceed to LLM).
        Otherwise a dict with 'category', 'matched', 'icd_hint', 'action' fields.
        'action' defaults to 'emergency' but can be 'mental_health' etc. per rule.
    """
    cfg = load_red_lines()
    all_text = "\n".join(_walk_strings(user_input))
    if not all_text.strip():
        return None

    for rule in cfg["red_lines"]:
        category = rule["category"]
        icd_hint = rule.get("icd_hint", "")
        action = rule.get("action", "emergency")

        for kw in rule.get("keywords", []):
            if kw in all_text:
                return {
                    "category": category,
                    "matched": kw,
                    "icd_hint": icd_hint,
                    "match_type": "keyword",
                    "action": action,
                }

        for pattern in rule.get("regex", []):
            m = re.search(pattern, all_text)
            if m:
                return {
                    "category": category,
                    "matched": m.group(0),
                    "icd_hint": icd_hint,
                    "match_type": "regex",
                    "action": action,
                }

    return None


def build_emergency_response(hit: dict[str, str]) -> dict[str, Any]:
    """Render the appropriate page template based on the hit's action type.

    Actions:
      - 'emergency' (default) → emergency_page (ED / 120)
      - 'mental_health'       → mental_health_page (crisis hotlines)
    """
    cfg = load_red_lines()
    action = hit.get("action", "emergency")

    page_key = {
        "mental_health": "mental_health_page",
    }.get(action, "emergency_page")
    page = cfg.get(page_key) or cfg["emergency_page"]

    body = page["body"]
    body = body.replace("{{category}}", hit["category"])
    body = body.replace("{{icd_hint}}", hit["icd_hint"] or "严重情况")

    return {
        "type": "emergency",
        "action_type": action,
        "title": page["title"],
        "headline": page["headline"],
        "body": body,
        "actions": page.get("actions", []),
        "match": hit,
    }
