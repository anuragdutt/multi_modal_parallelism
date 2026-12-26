"""Microbenchmark of the fused MoE Triton kernel against a cuBLAS reference on one GPU.

Question it answers: why does a Nemotron 3 Nano / Qwen3.5 / Jamba decode step take hundreds of
milliseconds on a V100 when its weight traffic predicts about ten? The routed experts run
through vLLM's Triton ``fused_moe_kernel``; Triton 3.x has no tensor-core (mma) lowering for
Volta, so ``tl.dot`` falls back to CUDA-core FMAs. The check times, for a few decode batch
sizes, (a) vLLM's ``fused_experts`` with the expert shapes of the model, (b) a loop of cuBLAS
GEMMs over the active experts moving the same weight bytes, and (c) a plain Triton ``tl.dot``
GEMM whose PTX is searched for ``mma`` instructions.

Run inside the job, on one idle GPU:

    CUDA_VISIBLE_DEVICES=0 python -m profiling.moe_kernel_check            # Nemotron 3 Nano shapes
    CUDA_VISIBLE_DEVICES=0 python -m profiling.moe_kernel_check --experts 64 --topk 8 \
        --hidden 2048 --inter 512                                         # Qwen3.5-35B-A3B (EP 4)

Writes ``results/kernels/moe_kernel_check_<gpu>_<ts>.json`` and prints the table.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import torch

from .config import REPO_ROOT

OUT_DIR = REPO_ROOT / "results" / "kernels"


def time_cuda(fn, warmup: int = 10, iters: int = 50) -> float:
    """Median wall time of ``fn`` in microseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def cublas_experts(hidden, w1, w2, topk_weights, topk_ids):
    """Reference: per active expert, gather its tokens and run two cuBLAS GEMMs."""
    out = torch.zeros_like(hidden)
    inter = w2.shape[-1]
    for expert in torch.unique(topk_ids).tolist():
        rows, slots = (topk_ids == expert).nonzero(as_tuple=True)
        x = hidden[rows]
        gate_up = x @ w1[expert].T
        act = torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:]
        y = act @ w2[expert].T
        out.index_add_(0, rows, y * topk_weights[rows, slots].unsqueeze(1).to(y.dtype))
    return out


def triton_dot_probe(m: int, n: int, k: int, dtype):
    """Time a plain Triton tl.dot GEMM against torch.matmul and report whether its PTX uses mma."""
    import triton
    import triton.language as tl

    @triton.jit
    def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn,
                      stride_cm, stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - kk * BLOCK_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - kk * BLOCK_K, other=0.0)
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(k, n, device="cuda", dtype=dtype)
    c = torch.empty(m, n, device="cuda", dtype=dtype)
    block_m, block_n, block_k = 16, 64, 64
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))

    def run():
        return matmul_kernel[grid](a, b, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                   c.stride(0), c.stride(1), BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k)

    compiled = run()
    ptx = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
    mma = len(re.findall(r"\bmma\.", ptx))
    fma = len(re.findall(r"\bfma\.rn\.f32", ptx))
    ref = a @ b
    err = (c.float() - ref.float()).abs().max().item()
    t_triton = time_cuda(run)
    t_cublas = time_cuda(lambda: torch.matmul(a, b))
    flops = 2.0 * m * n * k
    return {
        "m": m, "n": n, "k": k, "triton_us": t_triton, "cublas_us": t_cublas,
        "triton_tflops": flops / t_triton / 1e6, "cublas_tflops": flops / t_cublas / 1e6,
        "ptx_mma_instructions": mma, "ptx_fma_f32_instructions": fma, "max_abs_err_vs_cublas": err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experts", type=int, default=32, help="experts resident on this rank (128 / EP 4 for Nemotron)")
    parser.add_argument("--global-experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=2688)
    parser.add_argument("--inter", type=int, default=1856, help="per-expert intermediate size")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--layers", type=int, default=23, help="MoE layers per decode step, for the per-step projection")
    args = parser.parse_args()

    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, get_default_config

    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda")
    name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    e, n, k = args.experts, args.inter, args.hidden
    torch.manual_seed(0)
    w1 = (torch.randn(e, 2 * n, k, device=device, dtype=dtype) * 0.02)
    w2 = (torch.randn(e, k, n, device=device, dtype=dtype) * 0.02)
    expert_bytes = (w1[0].numel() + w2[0].numel()) * w1.element_size()
    rows = []
    for m in args.tokens:
        hidden = torch.randn(m, k, device=device, dtype=dtype)
        topk_ids = torch.stack([torch.randperm(e, device=device)[: args.topk] for _ in range(m)]).to(torch.int32)
        topk_weights = torch.softmax(torch.randn(m, args.topk, device=device), dim=-1)
        active = int(torch.unique(topk_ids).numel())
        config = get_default_config(m, e, 2 * n, k, args.topk, args.dtype, None)

        def run_fused():
            return fused_experts(hidden, w1, w2, topk_weights, topk_ids, global_num_experts=e)

        def run_cublas():
            return cublas_experts(hidden, w1, w2, topk_weights, topk_ids)

        out_fused = run_fused()
        out_ref = run_cublas()
        err = (out_fused.float() - out_ref.float()).abs().max().item()
        t_fused = time_cuda(run_fused)
        t_cublas = time_cuda(run_cublas)
        bytes_touched = active * expert_bytes
        rows.append({
            "tokens": m, "active_experts": active, "default_config": config,
            "fused_moe_us": t_fused, "cublas_loop_us": t_cublas,
            "fused_moe_gbps": bytes_touched / t_fused / 1e3, "cublas_loop_gbps": bytes_touched / t_cublas / 1e3,
            "weight_mib_touched": bytes_touched / 2**20, "max_abs_err": err,
            "fused_per_step_ms": t_fused * args.layers / 1000.0, "cublas_per_step_ms": t_cublas * args.layers / 1000.0,
        })
        print(f"   M={m:>4} experts={active:>3} | fused_moe {t_fused:8.0f} us ({bytes_touched / t_fused / 1e3:6.0f} GB/s)"
              f" | cuBLAS loop {t_cublas:8.0f} us ({bytes_touched / t_cublas / 1e3:6.0f} GB/s)"
              f" | x{t_fused / t_cublas:5.1f} | per step ({args.layers} layers): {t_fused * args.layers / 1000:7.1f} vs"
              f" {t_cublas * args.layers / 1000:6.1f} ms | err {err:.3g}")
    probe = triton_dot_probe(16, 2 * n, k, dtype)
    print(f"   tl.dot probe M=16,N={2 * n},K={k}: triton {probe['triton_us']:.0f} us ({probe['triton_tflops']:.2f} TFLOP/s)"
          f" vs cuBLAS {probe['cublas_us']:.0f} us ({probe['cublas_tflops']:.2f} TFLOP/s); PTX mma={probe['ptx_mma_instructions']}"
          f" fma.f32={probe['ptx_fma_f32_instructions']}")
    import triton
    result = {
        "gpu": name, "capability": f"{cap[0]}.{cap[1]}", "torch": torch.__version__, "triton": triton.__version__,
        "dtype": args.dtype, "experts_local": e, "global_experts": args.global_experts, "topk": args.topk,
        "hidden": k, "inter": n, "moe_layers_per_step": args.layers, "rows": rows, "triton_dot_probe": probe,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"moe_kernel_check_{name.replace(' ', '_')}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
