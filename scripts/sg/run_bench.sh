#!/usr/bin/env bash
# Host-side driver: start the designated SERVER for one layout, run the designated CLIENT (AIPerf) against it, stop it.
#   bash scripts/sg/run_bench.sh <layout> <model> [KEY=VAL ...]      # KEY=VAL are exported for serve.sh / bench.sh
#   e.g. CONCURRENCY=1,8,32 bash scripts/sg/run_bench.sh split2p2rot state-spaces/mamba-2.8b-hf OSL=128 REQUESTS=256
# Works on guppy (drives the mmp-sg container) and on ai-orion (runs directly in the venv) through scripts/sg/env.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
LAYOUT=${1:?layout}; MODEL=${2:?model}; shift 2
cd "$MMP_ROOT"
for kv in "$@"; do export "$kv"; done
mmp_pgrep_server && { echo "a vllm server is already running; stop it first (scripts/sg/stop_server.sh)"; exit 1; }
mmp_exec -d "bash $MMP_ROOT/scripts/sg/serve.sh $LAYOUT $MODEL"
echo "server starting ($LAYOUT, $MODEL, mode $MMP_MODE); waiting for $MMP_CLIENT_URL/v1/models ..."
for i in $(seq 1 240); do curl -fsS --max-time 5 "$MMP_CLIENT_URL/v1/models" >/dev/null 2>&1 && break; sleep 5; done
curl -fsS --max-time 5 "$MMP_CLIENT_URL/v1/models" >/dev/null || { echo "server did not come up; see logs/serve_${LAYOUT}_*.log"; bash scripts/sg/stop_server.sh; exit 1; }
mmp_exec "bash $MMP_ROOT/scripts/sg/bench.sh" || true
# record the server's KV capacity and block size next to the newest AIPerf artifact
SERVE_LOG=$(ls -t logs/serve_${LAYOUT}_*.log 2>/dev/null | head -1); ART=$(ls -td results/bench/*_${LAYOUT}_* 2>/dev/null | head -1)
if [ -n "$SERVE_LOG" ] && [ -d "$ART" ]; then
  "$MMP_PY" - "$SERVE_LOG" "$ART" <<'KVPY'
import json, re, sys
log, art = sys.argv[1:3]
text = open(log, errors="replace").read()
def grab(pattern):
    found = re.findall(pattern, text)
    return found[-1] if found else None
kv = grab(r"GPU KV cache size: ([\d,]+) tokens")
rec = dict(
    kv_cache_tokens=int(kv.replace(",", "")) if kv else None,
    max_concurrency=grab(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x"),
    block_size=grab(r"[Ss]etting attention block size to (\d+) tokens"),
    graph_capture=grab(r"Graph capturing finished in (\d+) secs"),
)
json.dump(rec, open(art + "/kv_capacity.json", "w"), indent=1)
print("kv capacity:", rec)
KVPY
fi
bash scripts/sg/stop_server.sh
