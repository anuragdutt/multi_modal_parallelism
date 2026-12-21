#!/usr/bin/env bash
# Usage: bash serve.sh tp   or   bash serve.sh sg
set -euo pipefail
cd /vllm
extra=()
case "${1:-}" in
  tp) ;;
  sg) extra=(--enable-sg-parallel --sg-rotate-roles --tensor-parallel-gate-size 2 --tensor-parallel-ssm-size 2) ;;
  *) echo 'Select tp or sg' >&2; exit 2 ;;
esac

export NCCL_P2P_DISABLE=1
# Use the same local checkpoint when available.
if [[ -f /tmp/huggingface-cache/hub/models--ai21labs--Jamba-v0.1/refs/main ]]; then
    export HF_HOME=/tmp/huggingface-cache HF_HUB_OFFLINE=1
fi
exec /vllm/.venv/bin/vllm serve ai21labs/Jamba-v0.1 \
    --served-model-name ai21labs/Jamba-v0.1 \
    --host 0.0.0.0 --port 8000 \
    --dtype float16 --tensor-parallel-size 4 \
    --enable-expert-parallel --enforce-eager \
    "${extra[@]}"
