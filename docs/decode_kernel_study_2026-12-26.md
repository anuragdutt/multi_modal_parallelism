# Decode kernel study: TP-4 against the SSM/gate split on V100 (Mamba-2.8B first)

Why: on orion the 2+2 split reached 0.45-0.60x of TP-4's output throughput for Mamba-2.8B
(`docs/sweep_plan_2026-12-26.md`, sections 8-9) and "TP-4 is highly optimized". This study takes the decode
step apart kernel by kernel (Nsight Systems, CUDA-graph node tracing, every rank), explains where the split's
time goes, and ranks the kernel-level optimisations (fusions, collective changes, placement changes) by the
time they can give back. Nsight Compute per-kernel counters are not available on orion (section 7).

Tooling (all in `profiling/`): `trace.py` records the traces (vLLM's own `bench latency` under `nsys profile
--cuda-graph-trace=node`, one iteration between cudaProfilerStart/Stop per worker, NVTX range per
`execute_model`), `analyze_trace.py` reconstructs decode steps per rank and writes
`results/traces/<tag>/<model>/analysis/report.md`; `ncu.py` is ready for when counters are allowed.

## 1. What one decode layer launches (Mamba-2.8B: d_model 2560, d_inner 5120, d_state 16, dt_rank 160, conv 4, 64 layers)

Per rank and per layer, B decode tokens, fp16 weights, CUDA graphs. "AR" = all-reduce. From
`vllm/model_executor/layers/mamba/mamba_mixer.py` (`forward_impl`, decode branch), `mamba_sg.py`
(`MambaSGExchange.project`, `reduce`) and `models/mamba.py` (gate-role mixer).

| step | TP-4 rank (d_inner/4 = 1280 channels) | split, SSM role (d_inner/2 = 2560 channels) | split, gate role (2560 channels) |
|---|---|---|---|
| norm | fused add + RMSNorm | same | same |
| in_proj | GEMM x‖z: 2560 → 2×1280 (13.1 MB) | GEMM x half: 2560 → 2560 (13.1 MB) | GEMM z half: 2560 → 2560 (13.1 MB) |
| conv | Triton `causal_conv1d_update`, conv state B×1280×4 | same on 2560 channels (2x state bytes) | - |
| x_proj | GEMM 1280 → 192 (0.5 MB) + **AR TP 4-way** (B×192 fp16) | GEMM 2560 → 192 (1.0 MB) + **AR role 2-way** | - |
| dt | `.contiguous()` copy, GEMM 160 → 1280 (0.4 MB) | copy, GEMM 160 → 2560 (0.8 MB) | - |
| scan | Triton `selective_state_update` with the z gate fused, SSM state B×1280×16 | same without the gate, state B×2560×16 (2x bytes) | - |
| gate | (inside the scan) | - | SiLU(z) (elementwise) |
| join | - | pad/`.contiguous()` copies, **PRODUCT AR pair 2-way** (B×2560 fp16) | same copies, **PRODUCT AR pair** |
| out_proj | GEMM 1280 → 2560 (6.6 MB) + **AR TP 4-way** (B×2560) | GEMM 2560 → 2560 (13.1 MB) + **AR role 2-way** into `output` | GEMM 2560 → 2560 (13.1 MB) + **AR role 2-way** |
| copy out | `output[:n] = out` | (written by the AR) | (written by the AR) |
| kernels / collectives | ~10 kernels + 2 AR | ~11 kernels + 3 AR | ~5 kernels + 2 AR |

Role rotation alternates the two columns per layer, so over a step each rank runs 32 SSM-role layers and
32 gate-role layers; without rotation two ranks run 64 SSM-role layers and two run 64 gate-role layers.

Hypotheses the traces test (H1-H5 are consequences of the table, not yet measured):

- **H1 (collectives)**: until 2026-12-26 the split's three per-layer collectives ran on PyNCCL and TP-4's two
  on the IPC custom kernel inside the graph. Measured on the 2026-12-26 sweep: split 0.45-0.60x. The custom
  all-reduce now serves the pair PRODUCT and role SUM too (`docs/sg_hybrid_implementation.md`); the quick A/B
  (`spec_bench_v100_car_quick`) and the traces show how much of the gap it closes.
- **H2 (duplicated out_proj)**: both roles compute `out_proj` for the pair's channel half, so each rank reads
  13.1 MB of out_proj per layer against TP-4's 6.6 MB: +0.42 GB per rank per step (64 layers), about +0.6 ms
  at the ~700 GB/s a V100 sustains, on every layer's critical path.
- **H3 (SSM width)**: the SSM role runs conv, x_proj, dt_proj and the scan on 2560 channels, twice TP-4's
  1280, while its pair partner idles; at B=1 these kernels are latency-bound (the scan state is 160 KB) so
  the width costs little, at B=64-256 the state traffic (B×2560×16×(2 or 4) B per layer) doubles.
- **H4 (launch floor)**: TP-4 launches ~770 graph nodes per step at B=1 in 4.7 ms, i.e. the step is
  dominated by per-node latency (a few µs each on V100), not by bytes; the split's SSM-role layer has ~14
  nodes against TP-4's ~12, the gate-role layer ~7. Kernel count per layer is therefore the lever at low
  concurrency, and bytes per layer (H2, H3) the lever at high concurrency.
- **H5 (waiting)**: the gate rank reaches the PRODUCT join after one GEMM and a SiLU and spins in the
  collective kernel until the SSM rank arrives; that wait appears as long collective kernels on the gate role
  and is intrinsic to the pair design (the two paths are unequal by construction).

## 2. Byte accounting per rank per step (fp16 weights, 64 layers)

| | TP-4 | split (rotated: 32 SSM + 32 gate layers) | split, fixed roles: SSM rank / gate rank |
|---|---|---|---|
| weights read per layer | 20.6 MB | 28.0 MB (SSM) / 26.2 MB (gate) | 28.0 / 26.2 MB |
| weights per step | 1.32 GB | 1.73 GB (+31 %) | 1.79 GB / 1.68 GB |
| SSM state traffic per step | 64 × B × 1280 × 16 × s × 2 | 32 × B × 2560 × 16 × s × 2 (same total, half the layers) | 64 × B × 2560 × 16 × s × 2 / 0 |
| collectives per step | 128 × 4-way | 96 × 2-way (SSM layers) + 64 × 2-way (gate layers) | 192 / 128 × 2-way |

`s` = state element size (2 or 4 B); weight bytes are the floor the GEMMs cannot beat. The duplicated
out_proj is the only weight item the split reads more of than TP-4.

## 3. Measurements

Filled from `results/traces/traces_v100/mamba-2.8b/analysis/report.md` (graph mode, B = 1, 8, 64; eager
mode with per-module NVTX at B = 8) and the quick A/B `results/sweeps/spec_bench_v100_car_quick`.

(pending)

## 4. Optimisations, ranked

(pending: each item carries the per-step time it recovers, taken from section 3)

Candidates, in the order the table of section 1 suggests:

1. Custom all-reduce for the split's collectives (done 2026-12-26; closes the H1 part of the gap).
2. TP-style out_proj sharding: after the join, each pair rank multiplies only its d_inner/4 channel quarter
   and the reduction becomes one 4-way custom all-reduce over the TP group instead of a 2-way role SUM:
   removes the duplicated out_proj bytes (H2, -0.42 GB per rank per step) for a slightly larger collective.
3. Fuse the residual add and the next layer's RMSNorm into the reducing kernel's epilogue (the pattern
   FlashInfer uses on Hopper): one fewer node per layer in both arms, and one fewer round trip of the
   hidden state.
4. Remove the pad/`.contiguous()` copies before the join and the `.contiguous()` before dt_proj by writing
   the producers into the layout the consumer wants (two to three nodes per SSM-role layer).
5. Fuse SiLU into the PRODUCT all-reduce (gate rank contributes raw z, the kernel applies SiLU while it
   loads): one node per gate-role layer; off the critical path unless H5 shows the gate rank is late.
6. Fuse the x_proj all-reduce and dt_proj chain (x_proj → AR → split → dt_proj) into one kernel for decode:
   the operands are tiny (B×192), the cost is three to four nodes per layer in every arm.
7. State dtype: fp16 SSM state halves H3's traffic in both arms (`--mamba-ssm-cache-dtype`); a numerical
   check against fp32 is needed first.

## 5. MoE hybrids (Nemotron 3 Nano, Qwen3.5, Jamba)

Separate problem, measured in `results/kernels/moe_kernel_check_*.json` (sweep plan section 10): Triton 3.x
emits no `mma` on compute capability 7.0, so the fused MoE kernel runs on CUDA cores at 14 GB/s (8.8x slower
than a cuBLAS loop at one token, 46x at 256). Kernel work for those models on V100 starts with the MoE path,
not with the SSM/gate exchange.

## 6. Method notes

- nsys 2024.4 (CUDA 12.6 module); `--trace=cuda,nvtx --sample=none --cpuctxsw=none --trace-fork-before-exec=true
  --cuda-graph-trace=node`; `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
- Decode steps come from the worker's NVTX range `execute_context_0(0)_generation_B(B)`; kernels are tied to
  the launch inside the range by correlation id, graph nodes by GPU order between matched launches; the
  first two decode steps of the profiled iteration are skipped.
- Collective kernels include the time spent waiting for the peer; the analysis reports them per rank so that
  the waiting role is visible (H5).

## 7. ncu status

`python -m profiling.ncu --check` on orion: `ERR_NVGPUCTRPERM` (driver `RmProfilingAdminOnly=1`): GPU
performance counters are administrator-only, so Nsight Compute cannot run there for a user. The command
prints the request for the administrators (`NVreg_RestrictProfilingToAdminUsers=0`). The chameleon V100 box
was not reachable on 2026-12-26 (key rejected on .208, timeout on .209). Until one of these changes, the
roofline position of each kernel is estimated from nsys durations and the byte counts of section 2.
