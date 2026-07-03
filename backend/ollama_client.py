"""Async Ollama HTTP client — streams tokens back via /api/chat.

Uses 127.0.0.1 (not localhost) explicitly to avoid the IPv6/podman conflict
noted during deployment (there's a separate podman Ollama on IPv6 :11434).
"""

from __future__ import annotations

import json
import os
from typing import AsyncIterator

import httpx

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3-tcm")


async def stream_chat(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> AsyncIterator[str]:
    """Yield generated tokens one chunk at a time via Ollama's /api/chat.

    Ollama returns newline-delimited JSON when stream=true. Each line is
    a message-delta dict {"message": {"content": "..."}} plus a final
    {"done": true} sentinel.
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature, "top_p": top_p},
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        async with client.stream(
            "POST", f"{OLLAMA_HOST}/api/chat", json=payload
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("done"):
                    break
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
