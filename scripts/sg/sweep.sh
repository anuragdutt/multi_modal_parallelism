#!/usr/bin/env bash
# Concurrency sweep for one model over the SG layouts, with the parameters agreed on 2026-12-21:
#   AIPerf spec_bench, OSL 128 with ignore_eos, prefix caching on (vLLM default), CUDA graphs on (EAGER=0),
#   EP on (--enable-expert-parallel), serving dtype from the host table (bf16 on A6000, fp16 on V100),
#   max_model_len 4096, max_num_seqs 256, concurrency 1..256 with request counts scaled per level.
#   bash scripts/sg/sweep.sh <model> [layouts...]           # default layouts: tp4 split2p2 split2p2rot
#   LEVELS="1 2 4 8" bash scripts/sg/sweep.sh nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 tp4 split2p2rot
# One run_bench.sh invocation per (layout, concurrency): server start, AIPerf run, server stop. The server's KV
# capacity and block size are recorded next to each AIPerf artifact (kv_capacity.json). Results: results/bench/.
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=${1:?model}; shift || true
LAYOUTS=${*:-"tp4 split2p2 split2p2rot"}
LEVELS=${LEVELS:-"1 2 4 8 16 32 64 128 256"}
requests_for() { case "$1" in 1|2) echo 64 ;; 4) echo 96 ;; 8) echo 128 ;; 16) echo 256 ;; *) echo 480 ;; esac; }
export DATASET=${DATASET:-spec_bench} OSL=${OSL:-128} WARMUP=${WARMUP:-8} MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096} MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}
export EAGER=${EAGER:-0} EXTRA=${EXTRA:---enable-expert-parallel}
cd "$MMP_ROOT"; mkdir -p logs
SWEEP_LOG=logs/sweep_$(basename "$MODEL")_$(date -u +%Y%m%dT%H%M%SZ).log
echo "sweep: $MODEL | layouts: $LAYOUTS | levels: $LEVELS | dtype $MMP_DTYPE | EXTRA='$EXTRA' | log $SWEEP_LOG"
for layout in $LAYOUTS; do
  for c in $LEVELS; do
    export CONCURRENCY=$c REQUESTS=$(requests_for "$c") TAG="c${c}"
    echo "== $(date -u +%H:%M:%S) $layout c=$c requests=$REQUESTS" | tee -a "$SWEEP_LOG"
    if ! bash scripts/sg/run_bench.sh "$layout" "$MODEL" >> "$SWEEP_LOG" 2>&1; then
      echo "   FAILED (see $SWEEP_LOG)" | tee -a "$SWEEP_LOG"
    fi
  done
done
echo "sweep done: $(ls -d results/bench/${DATASET}_*_$(basename "$MODEL")_* 2>/dev/null | wc -l) artifact dirs total"
