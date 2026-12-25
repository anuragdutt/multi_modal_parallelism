#!/usr/bin/env bash
# AIPerf client inside the mmp-sg container, in a venv on the repo mount (survives container recreation):
#   docker exec mmp-sg bash /workspace/scripts/sg/setup_client.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$MMP_ROOT"
if [ ! -x .aiperf-venv/bin/aiperf ]; then
  if command -v uv >/dev/null 2>&1 || [ -x "$HOME/.local/bin/uv" ]; then UV=$(command -v uv || echo "$HOME/.local/bin/uv"); "$UV" venv --python 3.12 .aiperf-venv >/dev/null && "$UV" pip install --python .aiperf-venv/bin/python -q "aiperf>=0.14,<0.15"
  else python3 -m venv .aiperf-venv && .aiperf-venv/bin/pip install -q --upgrade pip && .aiperf-venv/bin/pip install -q "aiperf>=0.14,<0.15"; fi
fi
echo "aiperf $(.aiperf-venv/bin/aiperf --version 2>/dev/null | head -1) at $MMP_ROOT/.aiperf-venv/bin/aiperf"
