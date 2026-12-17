#!/usr/bin/env bash
# Designated SERVER: start `vllm serve` inside mmp-sg for one named layout, recording the exact configuration.
#   docker exec -d mmp-sg bash /workspace/scripts/sg/serve.sh <layout> <model>
#   layouts: tp4 | tp2 | split2p2 | split2p2rot | split1p1        (split = Hazem's Dec SSM/gate design on mmp/main)
#   env knobs: PORT (8000, mapped to host 8001 by run.sh), DTYPE (bfloat16), MAX_MODEL_LEN (4096), MAX_NUM_SEQS (128),
#              GPU_MEM (0.90), NCCL_P2P_LEVEL (unset = NCCL default; SYS = fair transport on guppy), EAGER (0|1),
#              EXTRA ("..." appended verbatim), GPUS (CUDA_VISIBLE_DEVICES; default all)
# Writes /workspace/results/bench/current_server.json (read by bench.sh) and logs to /workspace/logs/serve_<layout>_<ts>.log.
set -euo pipefail
LAYOUT=${1:?layout}; MODEL=${2:?model}
PORT=${PORT:-8000}; DTYPE=${DTYPE:-bfloat16}; MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}; MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
GPU_MEM=${GPU_MEM:-0.90}; EAGER=${EAGER:-0}; EXTRA=${EXTRA:-}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}   # guppy: PCIe P2P hangs 2-rank NCCL communicators (branch groups)
case "$LAYOUT" in
  tp4)         TP=4; SG="" ;;
  tp2)         TP=2; SG="" ;;
  split2p2)    TP=4; SG="--enable-sg-parallel --tensor-parallel-ssm-size 2 --tensor-parallel-gate-size 2" ;;
  split2p2rot) TP=4; SG="--enable-sg-parallel --tensor-parallel-ssm-size 2 --tensor-parallel-gate-size 2 --sg-rotate-roles" ;;
  split1p1)    TP=2; SG="--enable-sg-parallel --tensor-parallel-ssm-size 1 --tensor-parallel-gate-size 1" ;;
  *) echo "unknown layout $LAYOUT"; exit 2 ;;
esac
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES="$GPUS"
TS=$(date -u +%Y%m%dT%H%M%SZ); LOG=/workspace/logs/serve_${LAYOUT}_${TS}.log
mkdir -p /workspace/logs /workspace/results/bench
ARGS="serve $MODEL --tensor-parallel-size $TP $SG --dtype $DTYPE --max-model-len $MAX_MODEL_LEN --max-num-seqs $MAX_NUM_SEQS --gpu-memory-utilization $GPU_MEM --port $PORT --host 0.0.0.0 --disable-log-requests"
[ "$EAGER" = 1 ] && ARGS="$ARGS --enforce-eager"
ARGS="$ARGS $EXTRA"
python3 - "$LAYOUT" "$MODEL" "$TP" "$SG" "$ARGS" "$LOG" <<'PY'
import json, os, subprocess, sys, time
layout, model, tp, sg, args, log = sys.argv[1:7]
def sha(p):
    try: return subprocess.check_output(["git", "-C", p, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception: return None
cfg = dict(layout=layout, model=model, tensor_parallel_size=int(tp), sg_flags=sg, vllm_args=args, log=log,
           dtype=os.environ.get("DTYPE"), max_model_len=os.environ.get("MAX_MODEL_LEN"), max_num_seqs=os.environ.get("MAX_NUM_SEQS"),
           gpu_memory_utilization=os.environ.get("GPU_MEM"), enforce_eager=os.environ.get("EAGER") == "1",
           cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
           repo=sha("/workspace"), vllm_fork=sha("/workspace/vllm_fork"), image=os.environ.get("MMP_IMAGE_TAG"),
           gpu=subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n")[0],
           started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
json.dump(cfg, open("/workspace/results/bench/current_server.json", "w"), indent=1)
print(json.dumps(cfg, indent=1))
PY
echo "== vllm $ARGS" | tee -a "$LOG"
exec vllm $ARGS >> "$LOG" 2>&1
