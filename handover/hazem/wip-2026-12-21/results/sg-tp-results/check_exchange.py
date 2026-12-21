"""Compare the exchange, padding and biased projection against a dense result on CPU."""

import tempfile
from types import SimpleNamespace as NS

import torch
import torch.distributed as d
import torch.multiprocessing as mp

from vllm import config
from vllm.distributed import parallel_state as ps
from vllm.model_executor.layers.mamba.mamba_sg import MambaSGExchange


def bundle(g):
    return NS(
        device_communicator=None,
        device_group=g,
        world_size=d.get_world_size(g),
        rank_in_group=d.get_rank(g),
    )


def check(r, n, k, init):
    d.init_process_group("gloo", init_method="file://" + init, world_size=n, rank=r)
    ps._TP = bundle(d.group.WORLD)
    cfg = NS(
        enable_sg_parallel=True,
        tensor_parallel_gate_size=k,
        tensor_parallel_ssm_size=n - k,
        sg_rotate_roles=True,
    )
    config.get_current_vllm_config = lambda: NS(parallel_config=cfg)
    if k * 2 == n and n > 2:
        for a in range(k):
            pair = [a, a + k]
            group = d.new_group(pair)
            if r in pair:
                ps._MAMBA_PAIR = bundle(group)
    torch.manual_seed(42)
    W = torch.randn(10, 48)
    bias = torch.randn(10)
    for idx in range(n):
        rotation = idx * k % n
        if rotation not in ps._MAMBA_BRANCH_GROUPS:
            for m in ps.mamba_branch_ranks(list(range(n)), k, rotation):
                g = d.new_group(m)
                if r in m:
                    ps._MAMBA_BRANCH_GROUPS[rotation] = bundle(g)
        ex = MambaSGExchange.for_mixer(cfg, 48, idx)
        for tokens in (1, 3, 5):
            xx = torch.randn(5, 48)
            gg = torch.randn(5, 48)

            def part(x, exchange=ex):
                return x.chunk(exchange.tp_size, -1)[exchange.tp_rank]

            loc = part(gg if ex.is_gate else xx[:tokens]).clone()
            out = torch.empty(5, 10)
            ex.project(loc, out, lambda x: (x @ part(W).T, bias), loc.shape[0])
            target = (gg[:tokens] * xx[:tokens]) @ W.T + bias
            torch.testing.assert_close(out[:tokens], target, atol=1e-5, rtol=1e-5)
    if not r:
        print("PASS gloo", k, n - k, flush=True)
    d.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as p:
        for n, k in [(2, 1), (4, 2), (3, 1), (3, 2), (5, 2), (5, 3)]:
            mp.start_processes(
                check, args=(n, k, p + f"/ipc{n}-{k}"), nprocs=n, start_method="fork"
            )
