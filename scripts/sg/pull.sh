#!/usr/bin/env bash
# One-command update of the project checkout AND the vLLM fork submodule, with a rebuild verdict.
#   bash scripts/sg/pull.sh
# Python-only changes in vllm_fork are live in the container immediately (editable install from the mount).
# If kernel sources changed, this prints the build command to run once.
set -euo pipefail
cd "$(dirname "$0")/../.."
OLD=$(git -C vllm_fork rev-parse HEAD 2>/dev/null || echo none)
git pull --ff-only
git submodule sync -q
NEW=$(git ls-tree HEAD vllm_fork | awk '{print $3}')
if ! git -C vllm_fork cat-file -e "$NEW^{commit}" 2>/dev/null; then
  BR=$(git config -f .gitmodules submodule.vllm.branch)
  git -C vllm_fork fetch -q --no-tags --depth 1 origin "$BR" || git -C vllm_fork fetch -q --no-tags --depth 1 origin "$NEW"
fi
git submodule update --init vllm_fork
echo "vllm_fork: $(git -C vllm_fork log --oneline -1)"
if [ "$OLD" != none ] && [ "$OLD" != "$NEW" ] && git -C vllm_fork cat-file -e "$OLD^{commit}" 2>/dev/null; then
  if git -C vllm_fork diff --quiet "$OLD" "$NEW" -- csrc CMakeLists.txt setup.py requirements cmake 2>/dev/null; then
    echo "kernel sources unchanged: no rebuild needed (Python changes are live in mmp-sg)"
  else
    echo "KERNEL SOURCES CHANGED between $OLD and $NEW: run once ->  docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh"
  fi
elif [ "$OLD" = none ]; then
  echo "first checkout: build once ->  docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh"
fi
