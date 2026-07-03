"""FastAPI entry point: static frontend + config + diagnosis SSE endpoint."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config_loader import load_consultation_flow
from .ollama_client import stream_chat
from .prompt_builder import build_messages
from .red_line_filter import build_emergency_response, scan

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ai-tcm-doctor")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="AI 老中医", version="0.1")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# Middleware to disable static file caching during development.
# Avoids "changed code but browser cached" confusion.
@app.middleware("http")
async def no_cache_static(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Mount static assets under /static
app.mount("/static", StaticFiles(directory=FRONTEND_DIR / "static"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/config")
async def get_config() -> JSONResponse:
    """Frontend fetches this on load to render the six-step flow dynamically."""
    return JSONResponse(load_consultation_flow())


def _sse_pack(event: str, data: Any) -> bytes:
    # Always JSON-encode: raw strings with '\n' would corrupt SSE framing
    # (each '\n' terminates the data field or the event).
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


@app.post("/api/diagnose")
async def diagnose(request: Request) -> StreamingResponse:
    """Two possible responses via SSE:

    1. Emergency (red-line hit): one 'emergency' event, then close.
    2. Normal: stream of 'token' events, then a 'done' event.
    """
    payload = await request.json()
    log.info("Diagnose request received")

    async def event_stream():
        # Layer 1 safety: front-end red-line filter
        hit = scan(payload)
        if hit:
            log.warning(f"Red-line hit: {hit['category']} (matched='{hit['matched']}')")
            yield _sse_pack("emergency", build_emergency_response(hit))
            return

        # Layer 2: LLM
        try:
            messages = build_messages(payload)
            log.info(f"Streaming from Ollama (model=qwen3-tcm)...")
            async for token in stream_chat(messages):
                yield _sse_pack("token", token)
            yield _sse_pack("done", {})
        except Exception as e:
            log.exception("LLM stream failed")
            yield _sse_pack("error", {"message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}
