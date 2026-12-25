#!/usr/bin/env bash
# Build (first time) or rebuild (after kernel-source changes) the vLLM fork for the V100s, inside the hold job and
# detached from this shell. Run on the login node:
#   bash hpc/orion/build.sh                      # then: tail -f ~/multi_modal_parallelism/logs/orion_build_*.log
# Uses the hold job's CPUs (8 by default: ~1 h); the CMake build dir lives on orion's local disk (/tmp/<user>-mmp-build).
set -euo pipefail
REPO=${REPO:-$HOME/multi_modal_parallelism}; mkdir -p "$REPO/logs"
LOG=$REPO/logs/orion_build_$(date +%Y%m%d_%H%M).log
nohup bash "$REPO/hpc/orion/on_orion.sh" bash docker/sg/build_vllm.sh > "$LOG" 2>&1 < /dev/null &   # stdin detached: srun would otherwise read it
echo "build started inside the hold job (launcher pid $!); log: $LOG"
