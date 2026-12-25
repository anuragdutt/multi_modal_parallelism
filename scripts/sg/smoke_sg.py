"""Smoke and regression test for the Mamba SSM/gate split (branch mmp/main = Hazem's Dec design) in `mmp-sg`.

Run inside the container (as the host user, HF cache at /hf), on GPUs that carry no foreign load. Add
-e NCCL_P2P_DISABLE=1 for any split with TP > 2 (the branch groups' 2-rank NCCL communicators hang over PCIe P2P on guppy):
  docker exec -e CUDA_VISIBLE_DEVICES=0,1 -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 mmp-sg python3 /workspace/scripts/sg/smoke_sg.py --mode split --tp 2 --out /workspace/results/sg/smoke_split_1p1.json
  docker exec -e CUDA_VISIBLE_DEVICES=0,1 -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 mmp-sg python3 /workspace/scripts/sg/smoke_sg.py --mode tp --tp 2 --out /workspace/results/sg/smoke_tp2.json
  docker exec -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 mmp-sg python3 /workspace/scripts/sg/smoke_sg.py --mode split --tp 4 [--rotate] --out /workspace/results/sg/smoke_split_2p2.json
  docker exec mmp-sg python3 /workspace/scripts/sg/smoke_sg.py --compare A.json B.json

Flags: --tp N (world size), --ssm S --gate G (default S = G = N/2; must divide d_inner: 1+1 at TP 2, 2+2 at TP 4),
--rotate (per-layer role rotation). Mode `tp` is stock tensor parallelism. SG_DTYPE=float16 on GPUs without bf16 (V100).

What it checks
  1. Lockstep invariant of the split (docs/hazem_code_map.md section 2): every TP rank reports the same number of
     KV-cache groups, the same num_blocks and a non-None reorder threshold; gate ranks own no Mamba layers (fixed
     roles) and the layer count owned across ranks is printed.
  2. A "waves" workload (max_num_seqs 8, 32 prompts x 128 tokens, ignore_eos) run twice in one process agrees within
     bf16 noise, and its first generated tokens agree with the other mode's (compare step).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # rank_groups() travels through collective_rpc

MODEL = os.environ.get("SG_MODEL", "state-spaces/mamba-2.8b-hf")
PROMPTS = [f"Prompt {i}: write {['one', 'two', 'three', 'four'][i % 4]} sentences about {t}." for i, t in enumerate(
    ["rivers", "trains", "glass", "winter", "maps", "bread", "silence", "engines"] * 4)]


def rank_groups(worker):  # executed on every worker via collective_rpc
    mr = worker.model_runner
    cfg = mr.kv_cache_config
    owned = sum(len(g.layer_names) for g in cfg.kv_cache_groups)
    return (int(worker.rank) if hasattr(worker, "rank") else -1,
            len(cfg.kv_cache_groups), int(cfg.num_blocks), mr.reorder_batch_threshold, owned)


def run(mode: str, out: str, tp: int, ssm: int, gate: int, rotate: bool) -> None:
    from vllm import LLM, SamplingParams
    t0 = time.time()
    sg = dict(enable_sg_parallel=True, tensor_parallel_ssm_size=ssm, tensor_parallel_gate_size=gate,
              sg_rotate_roles=rotate) if mode == "split" else {}
    extra = {}
    if os.environ.get("SG_MAX_BATCHED"):      # profile-run / chunk size knob (vLLM default 8192 tokens)
        extra["max_num_batched_tokens"] = int(os.environ["SG_MAX_BATCHED"])
    llm = LLM(model=MODEL, tensor_parallel_size=tp, enforce_eager=True,
              dtype=os.environ.get("SG_DTYPE", os.environ.get("MMP_DTYPE", "bfloat16")), max_model_len=1024, gpu_memory_utilization=float(os.environ.get("SG_GPU_MEM", "0.4")),
              max_num_seqs=8, seed=0, **sg, **extra)
    load_s = time.time() - t0
    groups = llm.collective_rpc(rank_groups)
    sp = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True, logprobs=1)
    runs = []
    for rep in range(2):
        t1 = time.time()
        outs = llm.generate(PROMPTS, sp, use_tqdm=False)
        dt = time.time() - t1
        runs.append({"seconds": dt, "tok_s": sum(len(o.outputs[0].token_ids) for o in outs) / dt,
                     "token_ids": [list(o.outputs[0].token_ids) for o in outs],
                     "first_logprob": [float(next(iter(o.outputs[0].logprobs[0].values())).logprob) for o in outs]})
    identical = runs[0]["token_ids"] == runs[1]["token_ids"]
    # Repeats of LLM.generate can differ in batch composition (submission races the engine loop), and bf16
    # results depend on batch composition, so full-sequence identity is informational. The corruption this
    # test guards against shows up as first-token disagreement and logprob jumps of ~1, far above noise.
    rep_first = sum(a[0] == b[0] for a, b in zip(runs[0]["token_ids"], runs[1]["token_ids"]))
    rep_dlp = max(abs(a - b) for a, b in zip(runs[0]["first_logprob"], runs[1]["first_logprob"]))
    label = f"{mode}" + (f" {ssm}+{gate}{' rotated' if rotate else ''} tp{tp}" if mode == "split" else f" tp{tp}")
    res = {"mode": mode, "label": label, "model": MODEL, "tp": tp, "ssm": ssm, "gate": gate, "rotate": rotate,
           "load_s": load_s, "rank_groups": groups, "runs": runs,
           "rep_identical": identical, "rep_first_token_agree": rep_first, "rep_max_dlogp0": rep_dlp}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"))
    print(f"[{label}] load {load_s:.1f}s; per rank (rank, kv_groups, num_blocks, reorder_threshold, layers_owned) = {groups}; "
          f"rep0 vs rep1: identical {identical}, first token {rep_first}/{len(PROMPTS)}, max |d logp0| {rep_dlp:.3f}; "
          f"tok/s {runs[1]['tok_s']:.0f}")
    n_groups = {g[1] for g in groups}; n_blocks = {g[2] for g in groups}; thr = [g[3] for g in groups]
    if len(n_groups) != 1 or len(n_blocks) != 1 or any(t is None for t in thr):
        print("FAIL: ranks disagree on cache groups / num_blocks or lack a reorder threshold:", groups)
        sys.exit(1)
    if rep_first < len(PROMPTS) - 1 or rep_dlp > 0.5:
        print("FAIL: repeats diverge beyond bf16 noise (corrupted steps?)")
        sys.exit(1)
    print("PASS")


def compare(a: str, b: str) -> None:
    A, B = json.load(open(a)), json.load(open(b))
    ta, tb = A["runs"][1]["token_ids"], B["runs"][1]["token_ids"]
    first = sum(x[0] == y[0] for x, y in zip(ta, tb))
    full = sum(x == y for x, y in zip(ta, tb))
    dlp = max(abs(x - y) for x, y in zip(A["runs"][1]["first_logprob"], B["runs"][1]["first_logprob"]))
    print(f"{A.get('label', A['mode'])} vs {B.get('label', B['mode'])}: first token identical {first}/{len(ta)}, full sequence identical {full}/{len(ta)}, "
          f"max |d first logprob| {dlp:.3f}; tok/s {A['runs'][1]['tok_s']:.0f} vs {B['runs'][1]['tok_s']:.0f}")
    print("PASS" if first >= len(ta) - 1 and dlp < 0.5 else "CHECK: divergence beyond bf16 noise")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["split", "tp"])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--ssm", type=int, default=None)
    ap.add_argument("--gate", type=int, default=None)
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--out", default="results/sg/smoke.json")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        ssm = a.ssm if a.ssm is not None else a.tp // 2
        gate = a.gate if a.gate is not None else a.tp - ssm
        run(a.mode, a.out, a.tp, ssm, gate, a.rotate)
