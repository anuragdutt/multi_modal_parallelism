#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone reproducer of the per-layer collective pattern of the 2+2 SSM/gate split (hazem/switch-ssm-gate),
without the vLLM engine. Ranks 0,1 = gate, 2,3 = SSM. Per layer:
  SSM ranks: all_reduce(x_proj partial [T, R]) on the SSM 2-rank group
  all ranks: all_to_all_single of channel slices [I/2, T] on the 4-rank group (pairs 0<->2, 1<->3, zero splits elsewhere)
  all ranks: product, out_proj GEMM, all_reduce([T, H]) on the own role's 2-rank group
Mode `torch`: plain torch.distributed groups (what his mamba_sg.py uses). Mode `vllm`: the same, but the groups are
vLLM's GroupCoordinators (TP group with pynccl device communicator for one all-reduce at the start, branch groups
without communicator), i.e. the real runtime path.
  torchrun --nproc_per_node=4 scripts/sg/repro_branch_collectives.py --mode torch --layers 64 --tokens 512
"""
import argparse, os, sys, time
import torch, torch.distributed as dist

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["torch", "vllm"], default="torch")
    ap.add_argument("--layers", type=int, default=64); ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--H", type=int, default=2560); ap.add_argument("--I", type=int, default=5120); ap.add_argument("--R", type=int, default=192)
    ap.add_argument("--warm-world", action="store_true", help="one all_reduce on the 4-rank group before the loop")
    ap.add_argument("--exchange", choices=["a2a", "p2p"], default="a2a", help="zero-split all_to_all_single (his code) or batched isend/irecv with the peer")
    ap.add_argument("--eager-init", action="store_true", help="init_process_group(device_id=...) so subgroups are created eagerly via ncclCommSplit")
    a = ap.parse_args()
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    assert world == 4
    torch.cuda.set_device(local); dev = torch.device("cuda", local)
    gate = rank < 2; role_ranks = [0, 1] if gate else [2, 3]; peer = (rank + 2) % 4
    if a.mode == "torch":
        if a.eager_init:
            dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
        else:
            dist.init_process_group("nccl", rank=rank, world_size=world)
        tp_pg = dist.group.WORLD
        g01 = dist.new_group([0, 1]); g23 = dist.new_group([2, 3]); role_pg = g01 if gate else g23
        pre = lambda x: x
    else:
        from vllm.distributed import init_distributed_environment, initialize_model_parallel, get_tp_group, get_world_group
        from vllm.distributed.parallel_state import init_model_parallel_group
        from vllm.config import VllmConfig, set_current_vllm_config
        init_distributed_environment(world_size=world, rank=rank, distributed_init_method="env://", local_rank=local)
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(tensor_model_parallel_size=4)
            tp = get_tp_group()
            branch = init_model_parallel_group([[0, 1], [2, 3]], get_world_group().local_rank, "nccl", group_name="mamba_branch", use_device_communicator=False)
        tp_pg = tp.device_group; role_pg = branch.device_group
        pre = lambda x: tp.all_reduce(x)  # pynccl path once per layer start, as the embedding/residual all-reduce would
    T, H, I, R = a.tokens, a.H, a.I, a.R; c = I // 2
    h = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    w_out = torch.randn(H, c, device=dev, dtype=torch.bfloat16) * 0.01
    send = torch.randn(c, T, device=dev, dtype=torch.bfloat16); recv = torch.empty_like(send)
    splits = [0, 0, 0, 0]; splits[peer] = c
    xp = torch.randn(T, R, device=dev, dtype=torch.bfloat16)
    if a.warm_world:
        dist.all_reduce(torch.ones(1, device=dev), group=tp_pg); torch.cuda.synchronize()
        if rank == 0: print("world group warmed", flush=True)
    t0 = time.time()
    for L in range(a.layers):
        if L == 0 and a.mode == "vllm":
            h = pre(h)
        if not gate:
            dist.all_reduce(xp, group=role_pg)
        if a.exchange == "a2a":
            dist.all_to_all_single(recv, send, output_split_sizes=splits, input_split_sizes=splits, group=tp_pg)
        else:
            reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, send, peer, group=tp_pg), dist.P2POp(dist.irecv, recv, peer, group=tp_pg)])
            for r_ in reqs: r_.wait()
        gated = (recv * send).transpose(0, 1).contiguous()          # [T, c]
        out = gated @ w_out.T                                       # [T, H]
        dist.all_reduce(out, group=role_pg)
        h = h + out
        torch.cuda.synchronize()
        if rank == 0:
            print(f"layer {L} ok ({time.time() - t0:.2f}s)", flush=True)
    dist.barrier()
    if rank == 0:
        print(f"ALL {a.layers} LAYERS OK in {time.time() - t0:.2f}s (mode {a.mode}, T={T})", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
