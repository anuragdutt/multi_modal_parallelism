#!/usr/bin/env bash
# Prompt check through the server/client path (host-side driver, guppy): for every model x layout, start the server,
# send the prompts in scripts/sg/prompts.txt to /v1/completions, record the outputs (or the server's rejection), stop.
#   bash scripts/sg/prompt_check.sh
#   MODELS="state-spaces/mamba-2.8b-hf" LAYOUTS="tp4 split2p2" bash scripts/sg/prompt_check.sh
# Env: EAGER (1: skip graph capture, default 1 for speed), MAX_TOKENS (48), WAIT (seconds for startup, 1200),
#      MAX_MODEL_LEN (4096), MAX_NUM_SEQS (16), GPU_MEM (0.90), EXTRA (extra vllm serve args), NCCL_P2P_DISABLE (1).
# Output: results/bench/prompt_check_<ts>.md and .jsonl
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$MMP_ROOT"
MODELS=${MODELS:-"state-spaces/mamba-2.8b-hf ai21labs/Jamba-v0.1 nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 Qwen/Qwen3.5-35B-A3B"}
LAYOUTS=${LAYOUTS:-"tp4 split2p2 split2p2rot"}
PROMPTS_FILE=${PROMPTS_FILE:-scripts/sg/prompts.txt}; MAX_TOKENS=${MAX_TOKENS:-48}; WAIT=${WAIT:-1200}
TS=$(date -u +%Y%m%dT%H%M%SZ); mkdir -p results/bench; MD=results/bench/prompt_check_$TS.md; JL=results/bench/prompt_check_$TS.jsonl
echo "# Prompt check $TS (host $(hostname -s), mode $MMP_MODE, dtype $MMP_DTYPE, eager=${EAGER:-1}, max_tokens $MAX_TOKENS, NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE)" > "$MD"
kill_all() { mmp_exec 'pkill -9 -f "vllm.*serve"; pkill -9 -f "VLLM::"; pkill -9 -f resource_tracker' 2>/dev/null; sleep 4; }
wait_free() { for i in $(seq 1 30); do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$m" -lt 300 ] && return 0; sleep 10; done; echo "WARN: GPUs not free"; }
for model in $MODELS; do for layout in $LAYOUTS; do
  kill_all; wait_free
  echo; echo "## $model | $layout" | tee -a "$MD"
  before=$(ls -t logs/serve_${layout}_*.log 2>/dev/null | head -1)
  EAGER="${EAGER:-1}" MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}" GPU_MEM="${GPU_MEM:-0.90}" EXTRA="${EXTRA:-}" mmp_exec -d "bash $MMP_ROOT/scripts/sg/serve.sh $layout $model"
  sleep 8; LOG=$(ls -t logs/serve_${layout}_*.log 2>/dev/null | head -1); t0=$(date +%s); up=0
  while [ $(( $(date +%s) - t0 )) -lt "$WAIT" ]; do
    curl -fsS --max-time 5 "$MMP_CLIENT_URL/v1/models" >/dev/null 2>&1 && { up=1; break; }
    mmp_pgrep_server || { sleep 5; curl -fsS --max-time 5 "$MMP_CLIENT_URL/v1/models" >/dev/null 2>&1 && up=1; break; }
    sleep 5
  done
  if [ "$up" = 1 ]; then
    echo "server up in $(( $(date +%s) - t0 )) s" | tee -a "$MD"
    while IFS= read -r prompt; do [ -z "$prompt" ] && continue
      payload=$("$MMP_PY" -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "prompt": sys.argv[2], "max_tokens": int(sys.argv[3]), "temperature": 0}))' "$model" "$prompt" "$MAX_TOKENS")
      resp=$(curl -s --max-time 300 "$MMP_CLIENT_URL/v1/completions" -H 'Content-Type: application/json' -d "$payload")
      "$MMP_PY" - "$model" "$layout" "$prompt" "$MD" "$JL" <<'PY' "$resp"
import json, sys
model, layout, prompt, md, jl, resp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
try:
    r = json.loads(resp); text = r["choices"][0]["text"]; usage = r.get("usage", {})
    line = f"- **prompt:** {prompt}\n  **output:** {json.dumps(text)}  (completion tokens {usage.get('completion_tokens')})"
    rec = dict(model=model, layout=layout, prompt=prompt, output=text, usage=usage, ok=True)
except Exception as e:
    line = f"- **prompt:** {prompt}\n  **ERROR:** {resp[:300]}"; rec = dict(model=model, layout=layout, prompt=prompt, error=resp[:500], ok=False)
print(line); open(md, "a").write(line + "\n"); open(jl, "a").write(json.dumps(rec) + "\n")
PY
    done < "$PROMPTS_FILE"
  else
    err=$(grep -v "qutlass" "$LOG" 2>/dev/null | grep "ValueError\|Value error\|Error:" | grep -v "ERROR 1[0-9]-\|RuntimeError: Engine core\|pydantic.dev\|For further" | sed -E 's/^\([A-Za-z]+ pid=[0-9]+\) //' | tail -1 | cut -c1-300)
    [ -z "$err" ] && err="server did not come up within $WAIT s (see $LOG)"
    echo "NOT SERVED: $err" | tee -a "$MD"; "$MMP_PY" -c "import json,sys; print(json.dumps(dict(model=sys.argv[1], layout=sys.argv[2], ok=False, error=sys.argv[3])))" "$model" "$layout" "$err" >> "$JL"
  fi
  bash scripts/sg/stop_server.sh >/dev/null 2>&1; kill_all
done; done
echo; echo "written: $MD"
