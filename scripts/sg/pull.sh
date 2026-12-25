#!/usr/bin/env bash
# One-command update of the project checkout AND the vLLM fork submodule, with a rebuild verdict.
#   bash scripts/sg/pull.sh
# Python-only changes in vllm_fork are live immediately (editable install: container mount on guppy, venv on ai-orion).
# If kernel sources changed, this prints the build command to run once.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$MMP_ROOT"
case "$MMP_MODE" in docker) REBUILD="docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh" ;; *) REBUILD="bash docker/sg/build_vllm.sh   (ai-orion: bash hpc/orion/build.sh)" ;; esac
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
    echo "kernel sources unchanged: no rebuild needed (Python changes are live through the editable install)"
  else
    echo "KERNEL SOURCES CHANGED between $OLD and $NEW: run once ->  $REBUILD"
  fi
elif [ "$OLD" = none ]; then
  echo "first checkout: build once ->  $REBUILD"
fi
