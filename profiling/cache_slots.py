# SPDX-License-Identifier: Apache-2.0
"""Per-rank cache geometry for one (model, layout): Hazem's ``InspectCache`` probe, extended.

Hazem's benchmark (vllm_fork/benchmarks/benchmark_mamba_sg.py) attached a worker extension that reported, per rank,
the number of SSM layers with cache state, the weight bytes, the cache blocks and the cache groups. This probe keeps
those fields and adds the Mamba state shapes, bytes per sequence and the derived number of sequence slots, so the
fixed-role and rotated splits can be compared with TP on cache capacity.

  python -m profiling.cache_slots --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 --layout split2p2rot
Loads the model once in eager mode with the sweep's serving settings; writes
results/sweeps/<run-tag>/<model-short>/<layout>/cache_slots.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # the probe function travels through collective_rpc

from profiling.config import LAYOUTS, RESULTS_ROOT, TP_SIZE, Environment, model_spec  # noqa: E402

SG_KWARGS = {
    "tp4": {},
    "tp4-nccl": dict(disable_custom_all_reduce=True),
    "split2p2": dict(enable_sg_parallel=True, tensor_parallel_ssm_size=2, tensor_parallel_gate_size=2),
    "split2p2rot": dict(enable_sg_parallel=True, tensor_parallel_ssm_size=2, tensor_parallel_gate_size=2, sg_rotate_roles=True),
}


class InspectCache:
    """Worker extension (Hazem's fields first, then the state geometry)."""

    def sg_cache_layout(self):
        from vllm.v1.kv_cache_interface import MambaSpec

        specs = self.get_kv_cache_spec()
        mamba = {name: spec for name, spec in specs.items() if isinstance(spec, MambaSpec)}
        cfg = self.model_runner.kv_cache_config
        example = next(iter(mamba.values()), None)
        groups = [dict(kind=type(g.kv_cache_spec).__name__, layers=len(g.layer_names),
                       block_size=getattr(g.kv_cache_spec, "block_size", None), page_size_bytes=g.kv_cache_spec.page_size_bytes)
                  for g in cfg.kv_cache_groups]
        return {
            "rank": int(getattr(self, "rank", -1)),
            "ssm_layers": len(mamba),
            "ssm_layer_indices": sorted(int(n.split(".layers.")[1].split(".")[0]) for n in mamba),
            "attention_layers": len(specs) - len(mamba),
            "weight_bytes": sum(p.nbytes for p in self.get_model().parameters()),
            "cache_blocks": int(cfg.num_blocks),
            "cache_groups": len(cfg.kv_cache_groups),
            "groups": groups,
            "mamba_block_size": getattr(example, "block_size", None) if example is not None else None,
            "mamba_state_shapes": [list(map(int, s)) for s in example.shapes] if example is not None else [],
            "mamba_state_dtypes": [str(d) for d in example.dtypes] if example is not None else [],
            "mamba_state_bytes_per_seq_per_layer": example.page_size_bytes if example is not None else 0,
            "mamba_state_bytes_per_seq_total": sum(s.page_size_bytes for s in mamba.values()),
            "reorder_batch_threshold": self.model_runner.reorder_batch_threshold,
        }


def probe(model_id: str, layout: str, env: Environment, max_num_seqs: int = 256) -> dict:
    from vllm import LLM

    spec = model_spec(model_id)
    t0 = time.time()
    llm = LLM(
        model=spec.model_id,
        dtype=env.dtype,
        tensor_parallel_size=TP_SIZE,
        enable_expert_parallel=spec.expert_parallel,
        enforce_eager=True,
        max_model_len=spec.max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=spec.gpu_memory_utilization,
        distributed_executor_backend="mp",
        worker_extension_cls="profiling.cache_slots.InspectCache",
        seed=0,
        **SG_KWARGS[layout],
    )
    ranks = sorted(llm.collective_rpc("sg_cache_layout"), key=lambda r: r["rank"])
    for r in ranks:
        bs = r["mamba_block_size"]
        r["mamba_sequence_slots"] = (r["cache_blocks"] * bs // spec.max_model_len) if (bs and r["ssm_layers"]) else 0
    return dict(model=spec.model_id, layout=layout, dtype=env.dtype, tensor_parallel_size=TP_SIZE,
                expert_parallel=spec.expert_parallel, max_model_len=spec.max_model_len, max_num_seqs=max_num_seqs,
                gpu_memory_utilization=spec.gpu_memory_utilization, serve_flags=LAYOUTS[layout],
                load_s=round(time.time() - t0, 1), host=env.host, ranks=ranks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layout", required=True, choices=sorted(SG_KWARGS))
    ap.add_argument("--run-tag", default="spec_bench_v100")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    env = Environment()
    spec = model_spec(a.model)
    report = probe(spec.model_id, a.layout, env)
    out = a.out or str(RESULTS_ROOT / a.run_tag / spec.short / a.layout / "cache_slots.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(report, open(out, "w"), indent=1)
    for r in report["ranks"]:
        print(f"rank {r['rank']}: ssm layers {r['ssm_layers']} {r['ssm_layer_indices'][:6]}{'...' if r['ssm_layers'] > 6 else ''}, "
              f"attention {r['attention_layers']}, blocks {r['cache_blocks']}, groups {r['cache_groups']} "
              f"{[(g['kind'][:5], g['layers']) for g in r['groups']]}, state/seq/layer {r['mamba_state_bytes_per_seq_per_layer']/2**20:.3f} MiB, "
              f"state/seq total {r['mamba_state_bytes_per_seq_total']/2**20:.2f} MiB, sequence slots {r['mamba_sequence_slots']}, "
              f"weights {r['weight_bytes']/2**30:.2f} GiB")
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
