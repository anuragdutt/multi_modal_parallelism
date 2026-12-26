#!/usr/bin/env bash

set -euo pipefail

MODE="${1:?Usage: $0 <sg|regular>}"
BASE_DIR="/home/adutt/masarani/vllm-falcon-benchmarking/ssm-gate-tp/results"
mkdir -p "$BASE_DIR"

for concurrency in 1 2 4 8 16 32 64 128; do
    output_dir="$BASE_DIR/isl512_osl128_c${concurrency}"
    mkdir -p "$output_dir"

    echo "Running $MODE at concurrency $concurrency"

    aiperf profile \
        --model tiiuae/falcon-mamba-7b \
        --tokenizer tiiuae/falcon-mamba-7b \
        --url http://localhost:8000 \
        --endpoint-type completions \
        --endpoint /v1/completions \
        --streaming \
        --synthetic-input-tokens-mean 512 \
        --synthetic-input-tokens-stddev 0 \
        --output-tokens-mean 128 \
        --output-tokens-stddev 0 \
        --concurrency "$concurrency" \
        --request-count 500 \
        --warmup-request-count 20 \
        --extra-inputs temperature:0 \
        --extra-inputs ignore_eos:true \
        2>&1 | tee "$output_dir/aiperf.log"
done