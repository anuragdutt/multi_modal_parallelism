#!/usr/bin/env bash

set -euo pipefail

MODE="${1:?Usage: $0 <sg|regular>}"
BASE_DIR="/home/adutt/masarani/vllm-falcon-benchmarking/ssm-gate-tp/results"
SPEED_BENCH_DIR="${SPEED_BENCH_DIR:?Set SPEED_BENCH_DIR to the directory containing the prepared SPEED-Bench JSONL files}"
DATASET_FILE="$SPEED_BENCH_DIR/throughput_1k.jsonl"

if [[ ! -f "$DATASET_FILE" ]]; then
    echo "SPEED-Bench dataset not found: $DATASET_FILE" >&2
    exit 1
fi

mkdir -p "$BASE_DIR"

for concurrency in 1 2 4 8 16 32 64 128; do
    output_dir="$BASE_DIR/speed_bench_throughput_1k_osl128_c${concurrency}"
    mkdir -p "$output_dir"

    echo "Running $MODE with SPEED-Bench throughput_1k at concurrency $concurrency"

    aiperf profile \
        --model tiiuae/falcon-mamba-7b \
        --tokenizer tiiuae/falcon-mamba-7b \
        --url http://localhost:8000 \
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
        2>&1 | tee "$output_dir/aiperf.log"
done
