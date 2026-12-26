#!/usr/bin/env bash
set -euo pipefail

# Benchmark the local OpenAI-compatible Jamba server with NVIDIA SPEED-Bench.
# AIPerf downloads and resolves the Hugging Face dataset on the first run.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" # AIPerf's resolved SPEED-Bench cache is relative to the working directory.

SERVER_URL="${SERVER_URL:-http://127.0.0.1:8000}"
DATASET="${DATASET:-speed_bench_throughput_1k}"
# This Jamba server has no chat template; its /v1/completions endpoint works.
# Use ENDPOINT_TYPE=chat only after configuring a chat template on the server.
ENDPOINT_TYPE="${ENDPOINT_TYPE:-completions}"
CONCURRENCY="${CONCURRENCY:-4}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-512}"
HF_HOME="${HF_HOME:-$SCRIPT_DIR/.cache/huggingface}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$SCRIPT_DIR/artifacts/${DATASET}_$(date -u +%Y%m%dT%H%M%SZ)}"
export HF_HOME

if [[ ! "$DATASET" =~ ^speed_bench_[a-z0-9_]+$ ]]; then
  echo "DATASET must be an AIPerf SPEED-Bench dataset name" >&2
  exit 2
fi
if [[ "$ENDPOINT_TYPE" != completions && "$ENDPOINT_TYPE" != chat ]]; then
  echo "ENDPOINT_TYPE must be completions or chat" >&2
  exit 2
fi
if [[ ! "$CONCURRENCY" =~ ^[1-9][0-9]*$ || ! "$OUTPUT_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
  echo "CONCURRENCY and OUTPUT_TOKENS must be positive integers" >&2
  exit 2
fi

if [[ -x "$SCRIPT_DIR/.venv/bin/aiperf" ]]; then
  AIPERF="$SCRIPT_DIR/.venv/bin/aiperf"
elif command -v aiperf >/dev/null 2>&1; then
  AIPERF="$(command -v aiperf)"
else
  echo "AIPerf is missing. Install it with:" >&2
  echo "  python3 -m venv '$SCRIPT_DIR/.venv'" >&2
  echo "  '$SCRIPT_DIR/.venv/bin/pip' install 'aiperf>=0.14,<0.15'" >&2
  exit 1
fi

if ! curl -fsS --max-time 10 "$SERVER_URL/v1/models" >/dev/null; then
  echo "Cannot reach the model server at $SERVER_URL/v1/models" >&2
  exit 1
fi

if [[ -n "${MODEL_ID:-}" ]]; then
  MODEL="$MODEL_ID"
else
  if ! command -v jq >/dev/null 2>&1; then
    echo "Install jq or set MODEL_ID to the served model ID" >&2
    exit 1
  fi
  MODEL="$(curl -fsS --max-time 10 "$SERVER_URL/v1/models" | jq -er '.data[0].id')"
fi

mkdir -p "$HF_HOME" "$ARTIFACT_DIR"
echo "Benchmarking $MODEL at $SERVER_URL using $DATASET (endpoint=$ENDPOINT_TYPE, concurrency=$CONCURRENCY)"
echo "Artifacts: $ARTIFACT_DIR"

"$AIPERF" profile \
  --model "$MODEL" \
  --url "$SERVER_URL" \
  --endpoint-type "$ENDPOINT_TYPE" \
  --streaming \
  --public-dataset "$DATASET" \
  --concurrency "$CONCURRENCY" \
  --osl "$OUTPUT_TOKENS" \
  --extra-inputs temperature:0 \
  --output-artifact-dir "$ARTIFACT_DIR" \
  "$@"
