#!/usr/bin/env bash
# One-command setup + start for macOS / Linux:  bash run_mac_linux.sh
set -e
cd "$(dirname "$0")/backend"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo "Starting AI Otoscope on http://localhost:8000 (Ctrl+C to stop)"
.venv/bin/python app.py
