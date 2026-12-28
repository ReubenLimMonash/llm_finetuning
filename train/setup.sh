#!/usr/bin/env bash
# TRAINING PC (Linux or WSL2). Checks the machine, then builds two environments,
# because the converter's dependencies can clash with Unsloth's.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v nvidia-smi >/dev/null || { echo "No NVIDIA GPU driver found."; exit 1; }
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "GPU memory: ${vram} MiB"
[ "$vram" -ge 10000 ] || echo "WARNING: under 10 GB. Train with --four-bit, or use a bigger GPU."

PY=""
for v in python3.12 python3.11 python3.13; do
  command -v "$v" >/dev/null && { PY=$v; break; }
done
[ -n "$PY" ] || { echo "Install Python 3.11, 3.12 or 3.13."; exit 1; }
command -v docker >/dev/null || echo "WARNING: Docker not found. It is needed for scoring."

$PY -m venv .venv-train
.venv-train/bin/pip install --upgrade pip
.venv-train/bin/pip install -r train/requirements.txt
.venv-train/bin/pip freeze > train/requirements.lock

$PY -m venv .venv-export
.venv-export/bin/pip install --upgrade pip
.venv-export/bin/pip install -r export/requirements.txt
.venv-export/bin/pip freeze > export/requirements.lock

echo "Done. Next steps are in README.md."
