"""Load and expose YAML configs for the frontend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@lru_cache(maxsize=1)
def load_consultation_flow() -> dict:
    """Load config/consultation_flow.yaml (cached)."""
    path = CONFIG_DIR / "consultation_flow.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_keys = {"chief_complaint", "basic_profile", "inspection",
                     "palpation", "inquiry", "diagnosis"}
    missing = required_keys - set(cfg.keys())
    if missing:
        raise ValueError(f"consultation_flow.yaml missing keys: {missing}")
    return cfg


@lru_cache(maxsize=1)
def load_red_lines() -> dict:
    """Load config/red_line_keywords.yaml (cached)."""
    path = CONFIG_DIR / "red_line_keywords.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "red_lines" not in cfg or "emergency_page" not in cfg:
        raise ValueError("red_line_keywords.yaml missing red_lines or emergency_page")
    return cfg


def clear_cache() -> None:
    """Bust caches (useful for hot-reload during development)."""
    load_consultation_flow.cache_clear()
    load_red_lines.cache_clear()
