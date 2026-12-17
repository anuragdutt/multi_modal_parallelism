#!/usr/bin/env bash
# Stop the vllm server inside mmp-sg (and its engine workers); GPUs must read ~4 MiB afterwards.
docker exec mmp-sg bash -c 'pkill -f "vllm serve" || true; sleep 3; pkill -9 -f "vllm serve" || true; pkill -9 -f "VLLM::EngineCore" || true; pkill -9 -f "multiprocessing.spawn\|multiprocessing.resource_tracker" || true' 2>/dev/null || true
sleep 3; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
