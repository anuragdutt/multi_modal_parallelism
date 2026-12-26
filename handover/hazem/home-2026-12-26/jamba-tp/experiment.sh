#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PATH="$PWD/.venv/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

server_url="${SERVER_URL:-http://127.0.0.1:8000}"
model="${MODEL_ID:-$(curl -fsS --max-time 10 "$server_url/v1/models" | jq -er '.data[0].id')}"
concurrency="${CONCURRENCY:-1,2,4}"
results="${ARTIFACT_DIR:-$PWD/artifacts/spec_bench_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ "$concurrency" == "1,2,4" && -z "${ARTIFACT_DIR:-}" ]]; then
    results="$PWD/artifacts/spec_bench_1_2_4"
    if [[ -e "$results" ]]; then
        echo "Results already exist at $results. Move them aside before retrying." >&2
        exit 1
    fi
    # The two local vLLM setups have the same model ID but different cache blocks.
    case "${PWD##*/}" in
        jamba-sg-tp) block=160 ;;
        jamba-tp) block=80 ;;
    esac
    if [[ -n "${block:-}" ]]; then
        cache=$(curl -fsS --max-time 10 "$server_url/metrics" | grep '^vllm:cache_config_info{' || true)
        if [[ "$cache" != *",block_size=\"$block\""* && "$cache" != *"{block_size=\"$block\""* ]]; then
            echo "Check $server_url. Expected the ${PWD##*/} server with block size $block." >&2
            exit 1
        fi
    fi
fi

# Start the matching server before running this script. TP and SG-TP share a model ID.
# The existing sweeps cover 8 through 512. Default to the three additional loads.
# Two passes over 480 prompts. Explicit run-length and UI options take precedence.
run_length=(--request-count 960)
ui=(--ui simple)
for option in "$@"; do
    case "${option%%=*}" in
        --request-count|--num-requests|--num-sessions|--num-conversations|--conversation-num|--benchmark-duration|--config|-f) run_length=() ;;
        --ui|--ui-type) ui=() ;;
    esac
done

echo "Results: $results"
exec aiperf profile \
    --model "$model" --url "$server_url" \
    --endpoint-type "${ENDPOINT_TYPE:-completions}" --streaming \
    --public-dataset spec_bench \
    --concurrency "$concurrency" \
    --osl "${OUTPUT_TOKENS:-128}" \
    --extra-inputs temperature:0 min_tokens:1 \
    --output-artifact-dir "$results" \
    "${run_length[@]}" "${ui[@]}" "$@"
