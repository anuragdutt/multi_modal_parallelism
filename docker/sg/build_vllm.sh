#!/usr/bin/env bash
# Build vLLM from the git checkout's own kernel sources and install it editable. Inside mmp-sg (guppy) or directly
# in a venv (ai-orion, with `source scripts/sg/env.sh` providing MMP_PY and the CUDA arch):
#   docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh          # first build: 30-60 min
#   docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh          # after a kernel change: incremental (ccache + build dir)
# Python-only changes need no rebuild at all: the editable install imports straight from /workspace/vllm_fork.
# Rebuild when csrc/, CMakeLists.txt, setup.py or requirements/ changed between pulls (scripts/sg/pull.sh tells you).
# Stale compiled extensions from a previous base are removed first so nothing old is ever imported.
set -euo pipefail
source "$(dirname "$0")/../../scripts/sg/env.sh"
SRC=${SRC:-$MMP_ROOT/vllm_fork}
if [ -z "${BUILD:-}" ]; then case "$MMP_MODE" in docker-inside) BUILD=/build ;; *) BUILD=/tmp/$(id -un)-mmp-build ;; esac; fi   # local disk; survives container recreation
mkdir -p "$MMP_ROOT/logs" "$BUILD/vllm_fork-build" "$BUILD/vllm_fork-deps" "$BUILD/ccache" "$BUILD/cargo-target"
LOG=${LOG:-$MMP_ROOT/logs/vllm_build_$(date +%Y%m%d_%H%M).log}
cd "$SRC"; test -f setup.py || { echo "no vLLM checkout at $SRC (git submodule update --init vllm_fork)"; exit 1; }
if [ "${CLEAN_SO:-1}" = 1 ]; then find "$SRC/vllm" -name "*.so" -type f -print -delete | sed "s|^|   removing stale |"; fi
# Heavy build output goes to local disk through symlinks; they are excluded locally, never committed.
[ -e build ] || ln -s "$BUILD/vllm_fork-build" build
[ -e .deps ] || ln -s "$BUILD/vllm_fork-deps" .deps
EXCL=$(git rev-parse --git-path info/exclude)
grep -qx 'build' "$EXCL" 2>/dev/null || printf 'build\n.deps\n' >> "$EXCL"
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$MMP_ARCH} MAX_JOBS=${MAX_JOBS:-$(nproc)} NVCC_THREADS=${NVCC_THREADS:-2} \
       VLLM_TARGET_DEVICE=cuda SETUPTOOLS_SCM_PRETEND_VERSION=${MMP_VERSION_LABEL:-0.24.0+mmp.g$(git rev-parse --short HEAD)} \
       CCACHE_DIR="$BUILD/ccache" CARGO_TARGET_DIR="$BUILD/cargo-target"
echo "== building $(git log --oneline -1) | arch $TORCH_CUDA_ARCH_LIST | MAX_JOBS=$MAX_JOBS NVCC_THREADS=$NVCC_THREADS | log $LOG"
START=$(date +%s)
"$MMP_PY" -m pip install --no-build-isolation --no-deps -v -e . > "$LOG" 2>&1 || { echo "BUILD FAILED, see $LOG"; tail -40 "$LOG"; exit 1; }
echo "== build finished in $(( ($(date +%s) - START) / 60 )) min"
cd /tmp && SRC="$SRC" "$MMP_PY" - <<'PY'
import os, vllm
p = os.path.dirname(vllm.__file__)
assert p == os.path.join(os.environ["SRC"], "vllm"), p
so = sorted(f for f in os.listdir(p) if f.endswith(".so"))
fa = os.path.exists(os.path.join(p, "vllm_flash_attn", "_vllm_fa2_C.abi3.so"))
from vllm import _custom_ops  # noqa: F401  (loads the compiled ops)
print("editable vllm from", p, "| extensions:", so, "| flash-attn fa2:", fa)
PY
echo "== OK: vLLM imports from the git checkout with freshly compiled extensions"
