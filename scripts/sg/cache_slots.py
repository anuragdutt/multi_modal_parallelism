"""Per-rank Mamba/KV cache geometry for one (model, layout): what the SSM/gate split changes in the cache.

Loads the model once in eager mode with the sweep's serving settings and asks every worker for its KV-cache groups,
blocks, Mamba layers and state bytes per sequence. Writes JSON to --out (default results/sweep/cache_slots_<layout>_<model>.json).
  python scripts/sg/cache_slots.py --layout split2p2rot --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # a function travels through collective_rpc

LAYOUTS = {
    "tp4": dict(tensor_parallel_size=4),
    "tp2": dict(tensor_parallel_size=2),
    "split2p2": dict(tensor_parallel_size=4, enable_sg_parallel=True, tensor_parallel_ssm_size=2, tensor_parallel_gate_size=2),
    "split2p2rot": dict(tensor_parallel_size=4, enable_sg_parallel=True, tensor_parallel_ssm_size=2, tensor_parallel_gate_size=2, sg_rotate_roles=True),
    "split1p1": dict(tensor_parallel_size=2, enable_sg_parallel=True, tensor_parallel_ssm_size=1, tensor_parallel_gate_size=1),
}


def cache_report(worker):  # runs on every worker
    mr = worker.model_runner
    cfg = mr.kv_cache_config
    specs = mr.get_kv_cache_spec()
    groups = []
    for g in cfg.kv_cache_groups:
        spec = g.kv_cache_spec
        groups.append(dict(kind=type(spec).__name__, layers=len(g.layer_names), block_size=getattr(spec, "block_size", None),
                           page_size_bytes=spec.page_size_bytes))
    mamba = {n: s for n, s in specs.items() if type(s).__name__ == "MambaSpec"}
    attn = {n: s for n, s in specs.items() if type(s).__name__ != "MambaSpec"}
    example = next(iter(mamba.values()), None)
    return dict(
        rank=int(getattr(worker, "rank", -1)),
        num_blocks=int(cfg.num_blocks),
        groups=groups,
        mamba_layers=sorted(int(n.split(".layers.")[1].split(".")[0]) for n in mamba) if mamba else [],
        attention_layers=len(attn),
        mamba_state_bytes_per_seq_per_layer=example.page_size_bytes if example is not None else 0,
        mamba_state_bytes_per_seq_total=sum(s.page_size_bytes for s in mamba.values()),
        mamba_state_shapes=[list(map(int, sh)) for sh in example.shapes] if example is not None else [],
        mamba_state_dtypes=[str(d) for d in example.dtypes] if example is not None else [],
        mamba_block_size=getattr(example, "block_size", None) if example is not None else None,
        reorder_batch_threshold=mr.reorder_batch_threshold,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layout", choices=sorted(LAYOUTS), required=True)
    ap.add_argument("--max-model-len", type=int, default=int(os.environ.get("MAX_MODEL_LEN", "4096")))
    ap.add_argument("--gpu-mem", type=float, default=float(os.environ.get("GPU_MEM", "0.90")))
    ap.add_argument("--max-num-seqs", type=int, default=int(os.environ.get("MAX_NUM_SEQS", "256")))
    ap.add_argument("--ep", action="store_true", help="--enable-expert-parallel (as in the sweep for MoE models)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from vllm import LLM

    t0 = time.time()
    llm = LLM(model=a.model, dtype=os.environ.get("MMP_DTYPE", "float16"), enforce_eager=True, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs, enable_expert_parallel=a.ep, seed=0, **LAYOUTS[a.layout])
    ranks = llm.collective_rpc(cache_report)
    report = dict(model=a.model, layout=a.layout, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
                  max_num_seqs=a.max_num_seqs, expert_parallel=a.ep, dtype=os.environ.get("MMP_DTYPE", "float16"),
                  load_s=round(time.time() - t0, 1), ranks=sorted(ranks, key=lambda r: r["rank"]))
    for r in report["ranks"]:
        blocks, bs = r["num_blocks"], r["mamba_block_size"]
        r["mamba_sequence_slots"] = (blocks * bs // a.max_model_len) if (bs and r["mamba_layers"]) else 0
    out = a.out or f"results/sweep/cache_slots_{a.layout}_{os.path.basename(a.model)}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(report, open(out, "w"), indent=1)
    for r in report["ranks"]:
        print(f"rank {r['rank']}: blocks {r['num_blocks']}, groups {[(g['kind'][:5], g['layers']) for g in r['groups']]}, "
              f"mamba layers {len(r['mamba_layers'])}, state/seq/layer {r['mamba_state_bytes_per_seq_per_layer']/2**20:.2f} MiB, "
              f"state/seq total {r['mamba_state_bytes_per_seq_total']/2**20:.1f} MiB, sequence slots {r['mamba_sequence_slots']}")
    print("written", out)


if __name__ == "__main__":
    sys.exit(main())
