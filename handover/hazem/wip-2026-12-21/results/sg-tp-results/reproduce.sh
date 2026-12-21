#!/usr/bin/env bash
# Run from a patched /vllm checkout on the four A6000s used in this comparison.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${MAMBA:=/tmp/sg-perf/mamba}"
: "${JAMBA:=/tmp/huggingface-cache/hub/models--ai21labs--Jamba-v0.1/snapshots/9efd11575ba791d9e3d25d4c8b670e78506b2df7}"
: "${RESULTS:=$(mktemp -d)}"
mkdir -p "$RESULTS"
RESULTS=$(cd "$RESULTS" && pwd)
export RESULTS MAMBA JAMBA
printf 'Results will be written to %s\n' "$RESULTS"
export NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=3
export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_TUNED_CONFIG_FOLDER="$here/moe-configs"
# This machine failed vLLM's inter-GPU peer probes.
export NCCL_P2P_DISABLE=1 VLLM_SKIP_P2P_CHECK=0
export VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1 VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1
export PYTHONPATH="$PWD:$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
bench=(.venv/bin/python benchmarks/benchmark_mamba_sg.py)
"${bench[@]}" --model "$MAMBA" --include-fixed --output "$RESULTS/mamba.json"
"${bench[@]}" --model "$JAMBA" --pack-jamba-experts --enforce-eager --tokens 16 --repeats 5 --save-logits --output "$RESULTS/jamba-resident.json"
"${bench[@]}" --model "$JAMBA" --pack-jamba-experts --tokens 16 --repeats 5 --include-fixed --save-logits --output "$RESULTS/jamba-graphs.json"
"${bench[@]}" --model "$MAMBA" --tp 2 --gate 1 --output "$RESULTS/mamba-tp2.json"
# Optional expanded FP32 comparison, including the direct logit check.
if [[ "${OFFLOAD_CHECK:-0}" == 1 ]]; then
    "${bench[@]}" --model "$JAMBA" --cpu-offload-gb 10 --enforce-eager --tokens 5 --repeats 3 --save-logits --output "$RESULTS/jamba-offload.json"
    .venv/bin/python "$here/compare.py" "$RESULTS"
fi

if [[ "${REFERENCE_CHECK:-0}" == 1 ]]; then
    script="$here/check_mamba_reference.py"
    .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 "$script" transformers
    for mode in tp rotated compare; do
        .venv/bin/python "$script" "$mode"
    done
fi
