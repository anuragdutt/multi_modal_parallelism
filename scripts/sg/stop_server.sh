#!/usr/bin/env bash
# Stop the vllm server inside mmp-sg (and its engine workers); GPUs must read ~4 MiB afterwards.
source "$(dirname "$0")/env.sh"
mmp_exec 'pkill -f "vllm.*serve" || true; sleep 3; pkill -9 -f "vllm.*serve" || true; pkill -9 -f "VLLM::" || true; pkill -9 -f "multiprocessing.resource_tracker" || true' 2>/dev/null || true
sleep 3; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '; echo
