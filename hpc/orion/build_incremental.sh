#!/usr/bin/env bash
# Rebuild the vLLM fork's CUDA extensions after a kernel change, inside the hold job and detached from this
# shell (see hpc/orion/cmake_build.sh for what runs). Run on the login node:
#   bash hpc/orion/build_incremental.sh          # then: tail -f ~/multi_modal_parallelism/logs/orion_cmake_build_*.log
# First run ~65 min (full compile, fills ccache); later runs minutes. Do not run while a measurement is in
# progress: it takes the job's 8 CPUs.
set -euo pipefail
REPO=${REPO:-$HOME/multi_modal_parallelism}; mkdir -p "$REPO/logs"
LOG=$REPO/logs/orion_cmake_build_$(date +%Y%m%d_%H%M).log
nohup bash "$REPO/hpc/orion/on_orion.sh" bash hpc/orion/cmake_build.sh > "$LOG" 2>&1 < /dev/null &   # stdin detached: srun would read it
echo "cmake build started inside the hold job (launcher pid $!); log: $LOG"
