#!/bin/sh
set -eu
cd "$(dirname "$0")"
# Run only to install or restore missing dependencies. No local files are uploaded.
ollama list >/dev/null
ollama show qwen3-vl:2b >/dev/null 2>&1 || ollama pull qwen3-vl:2b
test -x .venv/bin/python || python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.venv/bin/python -m pip install --no-cache-dir "transformers==4.57.6" "Pillow>=11" "playwright>=1.50"
.venv/bin/python weights.py
.venv/bin/python -m unittest -v
