#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal NCCL check used on 2026-12-17: a 4-rank all-reduce works, a 2-rank `new_group` all-reduce hangs (or
faults with an illegal memory access) on guppy unless NCCL_P2P_DISABLE=1.
  torchrun --standalone --nproc_per_node=4 scripts/sg/repro_subgroup_min.py [world|sub|both|sub2]
"""
import os, sys, torch, torch.distributed as dist
rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local); dev = torch.device("cuda", local)
dist.init_process_group("nccl", rank=rank, world_size=world)
what = sys.argv[1] if len(sys.argv) > 1 else "sub"
x = torch.ones(1 << 20, device=dev)
if what in ("world", "both"):
    dist.all_reduce(x); torch.cuda.synchronize(); print(f"[{rank}] world all_reduce ok", flush=True)
if what in ("sub", "both", "sub2"):
    g01 = dist.new_group([0, 1]); g23 = dist.new_group([2, 3]); g = g01 if rank < 2 else g23
    dist.all_reduce(x, group=g); torch.cuda.synchronize(); print(f"[{rank}] subgroup all_reduce ok", flush=True)
if what == "sub2":
    dist.all_reduce(x); torch.cuda.synchronize(); print(f"[{rank}] then world ok", flush=True)
dist.barrier()
if rank == 0:
    print("DONE", flush=True)
