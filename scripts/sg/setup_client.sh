#!/usr/bin/env bash
# AIPerf client inside the mmp-sg container, in a venv on the repo mount (survives container recreation):
#   docker exec mmp-sg bash /workspace/scripts/sg/setup_client.sh
set -euo pipefail
cd /workspace
if [ ! -x .aiperf-venv/bin/aiperf ]; then
  python3 -m venv .aiperf-venv
  .aiperf-venv/bin/pip install -q --upgrade pip
  .aiperf-venv/bin/pip install -q "aiperf>=0.14,<0.15"
fi
echo "aiperf $(.aiperf-venv/bin/aiperf --version 2>/dev/null | head -1) at /workspace/.aiperf-venv/bin/aiperf"
