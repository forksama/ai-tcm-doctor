#!/usr/bin/env bash
# Launch AI TCM Doctor frontend + API.
#
# Prereqs:
#   - Ollama running with qwen3-tcm model (ollama serve; ollama list should show it)
#   - .venv activated with requirements.txt installed
#
# Then open http://localhost:8000

set -e

cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "Missing .venv. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    exit 1
fi

exec .venv/bin/uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --reload
