#!/bin/sh
set -eu
cd "$(dirname "$0")"
if curl -fsS --max-time 5 http://127.0.0.1:8765/status 2>/dev/null | grep -q '"model": "qwen3-vl:2b"'; then
  echo "EviSlot is already running at http://127.0.0.1:8765/"
  exit 0
fi
if [ ! -x .venv/bin/python ]; then
  echo "Run ./setup.sh first." >&2
  exit 1
fi
exec .venv/bin/python server.py
