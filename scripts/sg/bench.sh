#!/usr/bin/env bash
# Designated CLIENT: AIPerf against the running server, inside mmp-sg (venv from setup_client.sh).
#   docker exec mmp-sg bash /workspace/scripts/sg/bench.sh
#   env: DATASET (spec_bench | speed_bench_throughput_1k | ...; the NVIDIA tutorial setup is spec_bench),
#        CONCURRENCY (comma list, default 1,8,32,128), OSL (128), REQUESTS (512 per concurrency), WARMUP (16),
#        URL (http://127.0.0.1:8000), ENDPOINT (completions), IGNORE_EOS (1), MIN_TOKENS (unset; Hazem used 1),
#        TAG (free text for the artifact dir name)
# Artifacts: /workspace/results/bench/<dataset>_<layout>_<model>_<ts>[_TAG]/ with the server's configuration copied in.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$MMP_ROOT"
AIPERF=$MMP_AIPERF; [ -x "$AIPERF" ] || { echo "run scripts/sg/setup_client.sh first (aiperf not found at $AIPERF)"; exit 1; }
DATASET=${DATASET:-spec_bench}; CONCURRENCY=${CONCURRENCY:-1,8,32,128}; OSL=${OSL:-128}; REQUESTS=${REQUESTS:-512}; WARMUP=${WARMUP:-16}
URL=${URL:-http://127.0.0.1:${PORT:-8000}}; ENDPOINT=${ENDPOINT:-completions}; IGNORE_EOS=${IGNORE_EOS:-1}; MIN_TOKENS=${MIN_TOKENS:-}
for i in $(seq 1 120); do curl -fsS --max-time 5 "$URL/v1/models" >/dev/null 2>&1 && break; sleep 5; done
MODEL=$(curl -fsS "$URL/v1/models" | "$MMP_PY" -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])")
SRV=$MMP_ROOT/results/bench/current_server.json; LAYOUT=$("$MMP_PY" -c "import json; print(json.load(open('$SRV'))['layout'])" 2>/dev/null || echo unknown)
TS=$(date -u +%Y%m%dT%H%M%SZ); ART=$MMP_ROOT/results/bench/${DATASET}_${LAYOUT}_$(basename "$MODEL")_${TS}${TAG:+_$TAG}
mkdir -p "$ART"; cp "$SRV" "$ART/server_config.json" 2>/dev/null || true
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$ART/nvidia_smi.csv" 2>/dev/null || true
EXTRA=(--extra-inputs temperature:0); [ "$IGNORE_EOS" = 1 ] && EXTRA+=(--extra-inputs ignore_eos:true); [ -n "$MIN_TOKENS" ] && EXTRA+=(--extra-inputs "min_tokens:$MIN_TOKENS")
echo "benchmarking $MODEL ($LAYOUT) at $URL: dataset $DATASET, concurrency $CONCURRENCY, osl $OSL, $REQUESTS requests per level -> $ART"
"$AIPERF" profile --model "$MODEL" --url "$URL" --endpoint-type "$ENDPOINT" --streaming \
  --public-dataset "$DATASET" --concurrency "$CONCURRENCY" --osl "$OSL" --request-count "$REQUESTS" --warmup-request-count "$WARMUP" \
  "${EXTRA[@]}" --output-artifact-dir "$ART" --ui simple "$@"
echo "artifacts: $ART"
