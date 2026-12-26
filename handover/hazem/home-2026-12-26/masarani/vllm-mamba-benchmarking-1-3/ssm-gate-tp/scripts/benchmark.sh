#!/usr/bin/env bash

set -euo pipefail

MODE="${1:?Usage: $0 <sg|regular>}"
case "$MODE" in
    sg|regular) ;;
    *)
        echo "Invalid mode '$MODE'. Expected 'sg' or 'regular'." >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${RESULTS_DIR:-$SCRIPT_DIR/../results}"
MODEL="${MODEL:-state-spaces/mamba-2.8b-hf}"
TOKENIZER="${TOKENIZER:-$MODEL}"
SERVER_URL="${SERVER_URL:-http://localhost:8000}"
SPEED_BENCH_DIR="${SPEED_BENCH_DIR:?Set SPEED_BENCH_DIR to the directory containing the prepared SPEED-Bench JSONL files}"
DATASET_FILE="$SPEED_BENCH_DIR/throughput_1k.jsonl"

if ! command -v aiperf >/dev/null 2>&1; then
    echo "aiperf is not installed or is not available on PATH." >&2
    exit 1
fi

if [[ ! -f "$DATASET_FILE" ]]; then
    echo "SPEED-Bench dataset not found: $DATASET_FILE" >&2
    exit 1
fi

if grep -Fq "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH" "$DATASET_FILE"; then
    echo "SPEED-Bench dataset contains masked Hugging Face records; prepare the full dataset before benchmarking." >&2
    exit 1
fi

mkdir -p "$BASE_DIR"

for concurrency in 1 2 4 8 16 32 64 128; do
    output_dir="$BASE_DIR/speed_bench_throughput_1k_osl128_c${concurrency}"
    mkdir -p "$output_dir"

    echo "Running $MODE with SPEED-Bench throughput_1k at concurrency $concurrency"

    aiperf profile \
        --model "$MODEL" \
        --tokenizer "$TOKENIZER" \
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
        --output-artifact-dir "$output_dir/artifacts" \
        2>&1 | tee "$output_dir/aiperf.log"
done
