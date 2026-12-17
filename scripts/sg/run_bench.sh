#!/usr/bin/env bash
# Host-side driver (guppy): server + client for one cell, then stop the server.
#   bash scripts/sg/run_bench.sh <layout> <model> [DATASET=spec_bench] [CONCURRENCY=1,8,32,128] [OSL=128] [NCCL_P2P_LEVEL=SYS] ...
#   e.g. NCCL_P2P_LEVEL=SYS bash scripts/sg/run_bench.sh split2p2 state-spaces/mamba-2.8b-hf
set -euo pipefail
LAYOUT=${1:?layout}; MODEL=${2:?model}; shift 2
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
cd "$(dirname "$0")/../.."
docker exec mmp-sg bash -c 'pgrep -f "vllm serve" >/dev/null && { echo "a server is already running in mmp-sg; stop it first (scripts/sg/stop_server.sh)"; exit 1; } || true'
ENVS=(); for kv in "$@"; do ENVS+=(-e "$kv"); done
for v in NCCL_P2P_LEVEL DTYPE MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM EAGER EXTRA GPUS DATASET CONCURRENCY OSL REQUESTS WARMUP TAG; do
  [ -n "${!v:-}" ] && ENVS+=(-e "$v=${!v}")
done
docker exec -d "${ENVS[@]}" mmp-sg bash /workspace/scripts/sg/serve.sh "$LAYOUT" "$MODEL"
echo "server starting ($LAYOUT, $MODEL); waiting for /v1/models on host port 8001 ..."
for i in $(seq 1 240); do curl -fsS --max-time 5 http://127.0.0.1:8001/v1/models >/dev/null 2>&1 && break; sleep 5; done
curl -fsS --max-time 5 http://127.0.0.1:8001/v1/models >/dev/null || { echo "server did not come up; see logs/serve_${LAYOUT}_*.log"; bash scripts/sg/stop_server.sh; exit 1; }
docker exec "${ENVS[@]}" mmp-sg bash /workspace/scripts/sg/bench.sh || true
bash scripts/sg/stop_server.sh
