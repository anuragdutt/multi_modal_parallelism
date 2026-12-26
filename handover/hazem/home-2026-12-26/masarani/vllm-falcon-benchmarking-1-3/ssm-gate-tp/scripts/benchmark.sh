#!/usr/bin/env bash

set -euo pipefail

MODE="${1:?Usage: $0 <sg|regular>}"
case "$MODE" in
    sg|regular) ;;
    *)
        echo "Invalid mode: $MODE (expected 'sg' or 'regular')" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/results}"
SPEED_BENCH_DIR="${SPEED_BENCH_DIR:?Set SPEED_BENCH_DIR to the directory containing the prepared SPEED-Bench JSONL files}"
DATASET_FILE="$SPEED_BENCH_DIR/throughput_1k.jsonl"
MODEL="${MODEL:-tiiuae/falcon-mamba-7b}"
SERVER_URL="${SERVER_URL:-http://localhost:8000}"

if ! command -v aiperf >/dev/null 2>&1; then
    echo "aiperf is not installed or is not available on PATH" >&2
    exit 1
fi

if [[ ! -f "$DATASET_FILE" ]]; then
    echo "SPEED-Bench dataset not found: $DATASET_FILE" >&2
    exit 1
fi

mkdir -p "$RESULTS_DIR"

for concurrency in 1 2 4 8 16 32 64 128; do
    output_dir="$RESULTS_DIR/speed_bench_throughput_1k_osl128_c${concurrency}"
    mkdir -p "$output_dir"

    echo "Running $MODE with SPEED-Bench throughput_1k at concurrency $concurrency"

    aiperf profile \
        --model "$MODEL" \
        --tokenizer "$MODEL" \
        --url "$SERVER_URL" \
        --endpoint-type completions \
        --endpoint /v1/completions \
        --streaming \
        --custom-dataset-type speed_bench_throughput_1k \
        --input-file "$DATASET_FILE" \
        --osl 128 \
        --concurrency "$concurrency" \
        --request-count 1536 \
        --warmup-request-count 20 \
        --extra-inputs temperature:0 \
        --output-artifact-dir "$output_dir" \
        2>&1 | tee "$output_dir/console.log"
done
