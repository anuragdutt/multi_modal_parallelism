#!/usr/bin/env bash
# Shared environment for the SG scripts. Source it:  source scripts/sg/env.sh
# Modes (MMP_MODE, auto-detected, override by exporting it):
#   docker-inside  inside the mmp-sg container on guppy (/workspace = repo, /hf = HF cache)
#   docker         on a host running the mmp-sg container (guppy): scripts drive it with `docker exec`
#   local          no container (ai-orion / SBU AI cluster, Slurm): scripts run directly in the venv ~/mmp-venv
# Host table: guppy = 4x RTX A6000 (arch 8.6, bf16, PCIe P2P broken -> NCCL_P2P_DISABLE=1)
#             orion (node ai01) = 4x Tesla V100 SXM2 32 GB (arch 7.0, fp16 only: no bf16, no FP8; NVLink mesh -> P2P on)
_mmp_here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -z "${MMP_MODE:-}" ]; then
  if [ -d /workspace/vllm_fork ] && [ "$_mmp_here" = /workspace ]; then MMP_MODE=docker-inside
  elif docker ps --format '{{.Names}}' 2>/dev/null | grep -qx mmp-sg; then MMP_MODE=docker
  else MMP_MODE=local; fi
fi
export MMP_MODE
_mmp_path_prepend() { case ":$PATH:" in *":$1:"*) ;; *) export PATH="$1:$PATH" ;; esac; }
case "$MMP_MODE" in
  docker-inside)
    export MMP_ROOT=/workspace MMP_PY=${MMP_PY:-python3} MMP_HOST=${MMP_HOST:-0.0.0.0}
    export MMP_CLIENT_URL=${MMP_CLIENT_URL:-http://127.0.0.1:${PORT:-8000}} HF_HOME=${HF_HOME:-/hf}
    : "${NCCL_P2P_DISABLE:=1}" ;;
  docker)
    export MMP_ROOT=${MMP_ROOT:-$_mmp_here} MMP_PY=${MMP_PY:-python3} MMP_HOST=${MMP_HOST:-0.0.0.0}
    export MMP_CLIENT_URL=${MMP_CLIENT_URL:-http://127.0.0.1:8001} ;;
  local)
    export MMP_ROOT=${MMP_ROOT:-$_mmp_here} MMP_PY=${MMP_PY:-$HOME/mmp-venv/bin/python} MMP_HOST=${MMP_HOST:-127.0.0.1}
    export MMP_CLIENT_URL=${MMP_CLIENT_URL:-http://127.0.0.1:${PORT:-8000}} HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    # toolchain: environment modules (also in non-login shells), CUDA 12.6 (CUDA 13 dropped Volta), venv, cargo
    if ! command -v module >/dev/null 2>&1; then
      for _f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash /usr/share/modules/init/bash; do
        [ -r "$_f" ] && . "$_f" && break; done; fi
    if command -v module >/dev/null 2>&1; then module load cuda/12.6 >/dev/null 2>&1 || true; fi
    if [ -z "${CUDA_HOME:-}" ]; then
      if command -v nvcc >/dev/null 2>&1; then CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
      elif [ -d /shared/software/cuda/12.6 ]; then CUDA_HOME=/shared/software/cuda/12.6
      else CUDA_HOME=/usr/local/cuda; fi
    fi
    export CUDA_HOME; _mmp_path_prepend "$CUDA_HOME/bin"
    # NVML user-space library matching the loaded kernel module (cluster nodes drift after driver updates;
    # nvidia-smi and pynvml, which vLLM uses, fail on a mismatch). Populated by hpc/orion/bootstrap.sh.
    _kmod=$( { grep -oE 'Kernel Module +[0-9.]+' /proc/driver/nvidia/version 2>/dev/null || true; } | awk '{print $NF}')
    if [ -n "$_kmod" ] && [ -d "$HOME/nvml-$_kmod/lib" ]; then
      case ":${LD_LIBRARY_PATH:-}:" in *":$HOME/nvml-$_kmod/lib:"*) ;; *) export LD_LIBRARY_PATH="$HOME/nvml-$_kmod/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;; esac
      _mmp_path_prepend "$HOME/nvml-$_kmod/bin"
    fi
    if [ -x "$MMP_PY" ]; then _venv=$(dirname "$(dirname "$MMP_PY")"); export VIRTUAL_ENV=$_venv; _mmp_path_prepend "$_venv/bin"; fi
    # (every line above must stay safe under `set -euo pipefail`: the scripts source this file with those options)
    if [ -d "$HOME/.cargo/bin" ]; then _mmp_path_prepend "$HOME/.cargo/bin"; fi
    if [ -x "$HOME/.local/bin/protoc" ]; then _mmp_path_prepend "$HOME/.local/bin"; export PROTOC=$HOME/.local/bin/protoc; fi   # vLLM's Rust server crate needs protoc
    export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false} ;;
esac
export MMP_VLLM=${MMP_VLLM:-$(dirname "$MMP_PY")/vllm}; if [ ! -x "$MMP_VLLM" ]; then export MMP_VLLM="$MMP_PY -m vllm.entrypoints.cli.main"; fi
export MMP_AIPERF=${MMP_AIPERF:-$MMP_ROOT/.aiperf-venv/bin/aiperf}
# GPU architecture: host table first, then a torch probe (slow, only when unknown), then the guppy default
case "$(hostname -s)" in
  guppy*)      : "${MMP_ARCH:=8.6}"; : "${NCCL_P2P_DISABLE:=1}" ;;
  ai01|orion*) : "${MMP_ARCH:=7.0}"; : "${NCCL_P2P_DISABLE:=0}" ;;
esac
if [ -z "${MMP_ARCH:-}" ]; then
  _caps=$("$MMP_PY" -c 'import torch; m,n = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0,0); print(f"{m}.{n}" if m else "")' 2>/dev/null || true)
  MMP_ARCH=${_caps:-8.6}
fi
export MMP_ARCH NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
# dtype follows the GPU: bf16 needs compute capability >= 8.0; V100 (7.0) serves in float16 everywhere
case "$MMP_ARCH" in
  7.*) export MMP_DTYPE=${MMP_DTYPE:-float16} VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0} ;;
  *)   export MMP_DTYPE=${MMP_DTYPE:-bfloat16} ;;
esac
# mmp_exec [-d] <command string>: run inside the environment (docker exec in docker mode, directly otherwise)
mmp_exec() {
  local detach=0; [ "$1" = -d ] && { detach=1; shift; }
  local envs=() v
  for v in NCCL_P2P_DISABLE MMP_DTYPE DTYPE EAGER MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM EXTRA GPUS DATASET CONCURRENCY OSL REQUESTS WARMUP TAG CUDA_VISIBLE_DEVICES VLLM_ALLOW_INSECURE_SERIALIZATION PORT HOST; do
    [ -n "${!v:-}" ] && envs+=(-e "$v=${!v}"); done
  case "$MMP_MODE" in
    docker) if [ $detach = 1 ]; then docker exec -d "${envs[@]}" mmp-sg bash -c "$*"; else docker exec "${envs[@]}" mmp-sg bash -c "$*"; fi ;;
    *)      if [ $detach = 1 ]; then nohup setsid bash -c "$*" >/dev/null 2>&1 & else bash -c "$*"; fi ;;
  esac
}
mmp_pgrep_server() { case "$MMP_MODE" in docker) docker exec mmp-sg pgrep -f "vllm serve" >/dev/null 2>&1 ;; *) pgrep -f "vllm.*serve" >/dev/null 2>&1 ;; esac; }
