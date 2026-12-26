#!/usr/bin/env bash
# SpecBench concurrency sweep, Hazem's AIPerf methodology, one server per (model, layout), one AIPerf run per level.
#   bash scripts/sg/sweep.sh <model> [layouts...]            # default layouts: tp4 split2p2rot split2p2
# Client (his flags): completions, streaming, --public-dataset spec_bench, --osl 128, temperature:0 min_tokens:1,
#   960 requests per level (two passes over the 480 prompts); IGNORE_EOS=1 switches to exactly 128 output tokens.
# Server: float16 (host table), CUDA graphs on, EP on for MoE models, max_num_seqs 256, max_model_len 4096
#   (Jamba: 2048, gpu_memory_utilization 0.95). See docs/sweep_plan_2026-12-26.md.
# Resumable: a level whose artifact dir already holds profile_export_aiperf.json is skipped.
#   LEVELS="1 2 4"  REQUESTS_MODE=scaled|hazem(default)  EAGER=0/1  EXTRA="..." override the defaults.
set -uo pipefail
source "$(dirname "$0")/env.sh"
MODEL=${1:?model}; shift || true
LAYOUTS=${*:-"tp4 split2p2rot split2p2"}
LEVELS=${LEVELS:-"1 2 4 8 16 32 64 128 256"}
REQUESTS_MODE=${REQUESTS_MODE:-hazem}
requests_for() { if [ "$REQUESTS_MODE" = scaled ]; then case "$1" in 1|2) echo 64 ;; 4) echo 96 ;; 8) echo 128 ;; 16) echo 256 ;; *) echo 480 ;; esac; else echo 960; fi; }
export DATASET=${DATASET:-spec_bench} OSL=${OSL:-128} IGNORE_EOS=${IGNORE_EOS:-0} MIN_TOKENS=${MIN_TOKENS:-1}
export EAGER=${EAGER:-0} MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}
case "$MODEL" in
  *Jamba*)   export MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048} GPU_MEM=${GPU_MEM:-0.95} EXTRA=${EXTRA:---enable-expert-parallel} ;;
  *mamba*|*Mamba*) export MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096} GPU_MEM=${GPU_MEM:-0.90} EXTRA=${EXTRA:-} ;;
  *)         export MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096} GPU_MEM=${GPU_MEM:-0.90} EXTRA=${EXTRA:---enable-expert-parallel} ;;
esac
cd "$MMP_ROOT"; mkdir -p logs results/bench
SWEEP_LOG=logs/sweep_$(basename "$MODEL")_$(date -u +%Y%m%dT%H%M%SZ).log
log() { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$SWEEP_LOG"; }
log "sweep $MODEL | layouts: $LAYOUTS | levels: $LEVELS | requests: $REQUESTS_MODE | dtype $MMP_DTYPE | eager $EAGER | max_model_len $MAX_MODEL_LEN | EXTRA='$EXTRA' | ignore_eos $IGNORE_EOS min_tokens $MIN_TOKENS"
done_level() { ls -d results/bench/${DATASET}_${1}_$(basename "$MODEL")_*_c${2} 2>/dev/null | while read -r d; do [ -f "$d/profile_export_aiperf.json" ] && echo "$d"; done | head -1; }
for layout in $LAYOUTS; do
  pending=""; for c in $LEVELS; do [ -n "$(done_level "$layout" "$c")" ] || pending="$pending $c"; done
  if [ -z "$pending" ]; then log "$layout: all levels present, skipping"; continue; fi
  if mmp_pgrep_server; then log "a vllm server is already running; stopping it first"; bash scripts/sg/stop_server.sh >/dev/null 2>&1; fi
  log "$layout: starting server (levels pending:$pending)"
  t0=$(date +%s); mmp_exec -d "bash $MMP_ROOT/scripts/sg/serve.sh $layout $MODEL"
  for i in $(seq 1 360); do curl -fsS --max-time 5 "$MMP_CLIENT_URL/v1/models" >/dev/null 2>&1 && break; mmp_pgrep_server || break; sleep 5; done
  if ! curl -fsS --max-time 5 "$MMP_CLIENT_URL/v1/models" >/dev/null 2>&1; then log "$layout: SERVER FAILED to start (see logs/serve_${layout}_*.log)"; bash scripts/sg/stop_server.sh >/dev/null 2>&1; continue; fi
  STARTUP=$(( $(date +%s) - t0 )); SERVE_LOG=$(ls -t logs/serve_${layout}_*.log | head -1); log "$layout: server up in ${STARTUP}s ($SERVE_LOG)"
  first=1
  for c in $pending; do
    export CONCURRENCY=$c REQUESTS=$(requests_for "$c") TAG="c${c}" WARMUP=$([ $first = 1 ] && echo 8 || echo 0); first=0
    log "$layout c=$c: $REQUESTS requests, warmup $WARMUP"
    load_before=$(cut -d" " -f1 /proc/loadavg)
    if mmp_exec "bash $MMP_ROOT/scripts/sg/bench.sh" >> "$SWEEP_LOG" 2>&1; then
      ART=$(ls -td results/bench/${DATASET}_${layout}_$(basename "$MODEL")_*_c${c} | head -1)
      "$MMP_PY" - "$SERVE_LOG" "$ART" "$STARTUP" "$load_before" "$(cut -d' ' -f1 /proc/loadavg)" <<'KVPY'
import json, re, sys
log, art, startup, load_before, load_after = sys.argv[1:6]
text = open(log, errors="replace").read()
def grab(p):
    f = re.findall(p, text); return f[-1] if f else None
kv = grab(r"GPU KV cache size: ([\d,]+) tokens")
json.dump(dict(kv_cache_tokens=int(kv.replace(",", "")) if kv else None,
               max_concurrency=grab(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x"),
               block_size=grab(r"[Ss]etting attention block size to (\d+) tokens"),
               graph_capture_s=grab(r"Graph capturing finished in (\d+) secs"),
               available_kv_memory=re.findall(r"Available KV cache memory: ([\d.]+ GiB)", text),
               server_startup_s=int(startup), load1_before=float(load_before), load1_after=float(load_after), ncpu=__import__("os").cpu_count()),
          open(art + "/kv_capacity.json", "w"), indent=1)
KVPY
      log "$layout c=$c: done -> $ART"
    else
      log "$layout c=$c: AIPERF FAILED"
    fi
  done
  bash scripts/sg/stop_server.sh >> "$SWEEP_LOG" 2>&1; log "$layout: server stopped"
done
log "sweep finished for $MODEL"
