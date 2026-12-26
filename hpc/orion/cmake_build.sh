#!/usr/bin/env bash
# Incremental build of the vLLM fork's CUDA extensions, run INSIDE the hold job (launch it with
# hpc/orion/build_incremental.sh from the login node). vLLM's documented CMake workflow
# (docs/contributing/incremental_build.md): one persistent Ninja build directory on orion's local disk plus
# ccache in ~/.cache/ccache (NFS, survives job rollovers), then `install` copies the .so files into
# vllm_fork/vllm, i.e. straight into the editable install. First run compiles everything (~65 min on 8 CPUs
# for sm_70) and fills the cache; a kernel edit afterwards rebuilds in minutes.
# Python-only changes never need this: the editable install imports vllm_fork/vllm directly.
set -euo pipefail
: "${MMP_ROOT:?source scripts/sg/env.sh first}"; : "${MMP_PY:?}"; : "${CUDA_HOME:?}"; : "${MMP_ARCH:?}"
SRC=${SRC:-$MMP_ROOT/vllm_fork}
BASE=${BUILD_BASE:-/tmp/$(id -un)-mmp-build}          # local disk; the pip build of 2026-12-25 left its deps here
BUILD=$BASE/cmake-build-release
JOBS=${MAX_JOBS:-$(nproc)}
export NVCC_THREADS=${NVCC_THREADS:-2} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$MMP_ARCH}
export CCACHE_DIR=${CCACHE_DIR:-$HOME/.cache/ccache} CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-20G} PATH=$HOME/.local/bin:$PATH
command -v ccache >/dev/null || { echo "ccache not found (hpc/orion/README.md: static binary in ~/.local/bin)"; exit 1; }
DEPS=$BASE/vllm_fork-deps; [ -d "$DEPS" ] || DEPS=$BASE/deps
mkdir -p "$BUILD" "$DEPS"
cd "$SRC"; test -f CMakeLists.txt || { echo "no vLLM checkout at $SRC"; exit 1; }
echo "== $(date -u +%FT%TZ) building $(git log --oneline -1) | arch $TORCH_CUDA_ARCH_LIST | $JOBS jobs x $NVCC_THREADS nvcc threads | $BUILD"
START=$(date +%s)
cmake -G Ninja -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DVLLM_TARGET_DEVICE=cuda -DVLLM_PYTHON_EXECUTABLE="$MMP_PY" \
  -DCMAKE_INSTALL_PREFIX="$SRC" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DNVCC_THREADS="$NVCC_THREADS" \
  -DFETCHCONTENT_BASE_DIR="$DEPS" -DCMAKE_JOB_POOLS="compile=$JOBS" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build "$BUILD" --target install -j "$JOBS"
echo "== build finished in $(( ($(date +%s) - START) / 60 )) min | $(ccache -s 2>/dev/null | grep -E '^ *(Hits|Misses):' | tr -s ' ' | tr '\n' ' ')"
cd /tmp && SRC="$SRC" "$MMP_PY" - <<'PY'
import os, vllm
p = os.path.dirname(vllm.__file__)
assert p == os.path.join(os.environ["SRC"], "vllm"), p
from vllm import _custom_ops as ops
so = sorted(f for f in os.listdir(p) if f.endswith(".so"))
print("editable vllm from", p, "| extensions:", so, "| custom all-reduce with reduce_op:", ops.custom_ar_supports_reduce_op())
PY
echo "== OK: vLLM imports from the git checkout with the freshly built extensions"
