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

## 3. Measurements (Mamba-2.8B, graph mode, custom all-reduce on, nsys node tracing)

Traces: `results/traces/traces_v100/mamba-2.8b/` (`trace.nsys-rep` and `trace.sqlite` stay on orion, 35-42 MiB
each; the analysis, run records and nsys kernel summaries are in the repo). Numbers are per rank and per decode
step, mean over 29 decode steps of the profiled iteration; node tracing inflates a step by ~25 % (TP-4 at B=1:
6.2 ms traced against the 4.74 ms ITL AIPerf measured), so compare columns, not absolute values.

### 3.1 Step time and classes (rank 0; the split's four ranks are within 1 % of each other under rotation)

| | B=1 TP-4 | B=1 split | B=8 TP-4 | B=8 split | B=64 TP-4 | B=64 split |
|---|---|---|---|---|---|---|
| step span, us | 6,201 | 6,550 (1.06x) | 8,154 | 8,544 (1.05x) | 10,412 | 13,095 (1.26x) |
| GPU busy, us | 5,590 | 6,151 | 7,564 | 8,134 | 9,979 | 12,778 |
| kernels per step | 725 | 597 | 791 | 727 | 726 | 598 |
| gemm, us | 3,258 (321) | 3,353 (225) | 5,226 (386) | 4,632 (354) | 5,824 (321) | 6,497 (225) |
| collective, us | 926 (130) | 1,761 (162) | 853 (130) | 2,454 (162) | 1,898 (130) | 4,460 (162) |
| ssm + conv, us | 505 (128) | 251 (64) | 562 (128) | 296 (64) | 1,058 (128) | 822 (64) |
| elementwise + norm, us | 722 (145) | 734 (145) | 736 (146) | 702 (146) | 939 (146) | 903 (146) |
| memcpy, us | 155 (76) | 27 (12) | 162 (76) | 27 (12) | 190 (76) | 28 (12) |

(launches per step in parentheses.) The split launches fewer kernels per rank because its gate-role layers
are short, and it has no `output[:n] = out` copy (the reducing kernel writes the mixer output directly).

### 3.2 The kernels that scale with batch (mean us per launch, rank 0)

| kernel | role | B=1 TP / split | B=8 TP / split | B=64 TP / split |
|---|---|---|---|---|
| `Kernel2` / `gemv2T_kernel_val` (cuBLAS GEMM/GEMV) | projections | 11.3 / 16.2 | 18.6 / 21.2 | 21.7 / 33.0 |
| `cross_device_reduce_1stage` (custom all-reduce, wait included) | collectives | 7.0 / 10.8 | 6.3 / 15.0 | 14.0 / 27.1 |
| `_selective_scan_update_kernel` (Triton) | scan, 1280 vs 2560 channels | 4.2 / 4.2 | 5.1 / 5.5 | 11.7 / 19.6 |
| `_causal_conv1d_update_kernel` (Triton) | conv, 1280 vs 2560 channels | 3.7 / 3.7 | 3.6 / 3.8 | 4.8 / 6.1 |
| `splitKreduce_kernel` (cuBLAS split-K epilogue) | after in_proj / out_proj / x_proj | 4.1 / 4.2 | 3.5 / 3.4 | 3.9 / 4.1 |
| `unrolled_elementwise_kernel` (strided copy before the scan) | mixer | 6.3 / 7.4 | 6.3 / 7.5 | 6.4 / 7.5 |
| `triton_red_fused_fused_add_rms_norm_0` | norm | 3.5 / 3.5 | 3.6 / 3.6 | 4.3 / 4.2 |

### 3.3 One layer in order (eager trace with per-module NVTX, B=8, real kernel durations; the collectives spin
on the CPU-bound eager pace and are not timings)

TP-4 layer, 15 launches: `rms_norm` 3.6 | in_proj `Kernel2` 29.8 + `splitKreduce` 3.9 | conv 2.9 | x_proj
`gemmSN_TN` **17.1** + memcpy 1.2 + all-reduce | dt_proj `Kernel2` 7.3 | strided copy 6.1 | scan 4.3 | out_proj
`Kernel2` 15.6 + `splitKreduce` 2.3 + memcpy 1.3 + all-reduce | output memcpy 1.2.

Split, SSM-role layer, 17 launches: `fused_add_rms_norm` 3.4 | in_proj (x half) `Kernel2` 24.7 + `splitKreduce`
2.4 | conv 3.4 | x_proj `Kernel2` 9.4 + `splitKreduce` 3.3 | memcpy 1.2 + role SUM | dt_proj `Kernel2` 4.7 |
strided copy 6.8 | scan 4.7 | memcpy 1.2 + pair PRODUCT (7.4 when the peer is ready) | out_proj (half)
`Kernel2` **27.7** + `splitKreduce` 2.8 | memcpy 1.9 + role SUM.

Split, gate-role layer: norm | in_proj (z half) `Kernel2` ~25 + `splitKreduce` | SiLU 5.1 | memcpy + pair PRODUCT
(waits for the SSM chain) | out_proj (half) `Kernel2` ~28 + `splitKreduce` | memcpy + role SUM.

### 3.4 Reading

- **H1 confirmed and fixed.** With the custom kernel the collective class at B=1 is 1.76 ms for 162 launches
  (10.8 us each, waiting included) against 5.7 ms the PyNCCL path cost (section 11 of the sweep plan). At
  B=1 and B=8 the whole split-vs-TP difference is +0.35-0.4 ms per step (+5-6 %): one more collective per
  layer and the gate rank's wait, minus the savings of lighter gate layers.
- **H2 confirmed.** out_proj on the pair's channel half is 27.7 us against TP-4's 15.6 us at B=8 (+12 us
  per layer, +0.8 ms per step); at B=64 the GEMM class is +673 us per step although the split launches
  fewer GEMMs.
- **H3 confirmed at B=64.** The scan on 2560 channels takes 19.6 us against 11.7 (+8 us per layer), the conv
  +1.3 us; at B=1 and B=8 both are latency-bound and cost the same. Together with H2 this is the +2.8 ms per
  step (+26 %) at B=64, i.e. the ITL gap the quick A/B measured at c=64.
- **H4 confirmed.** 725 graph nodes in 6.2 ms at B=1: the TP-4 step is a chain of 5-30 us kernels; the
  per-layer kernel count, not bytes, sets the floor at low concurrency. The split's SSM-role layer has 17
  launches against TP-4's 15.
- **H5 confirmed.** The split's collective means (10.8 / 15.0 / 27.1 us) exceed the intrinsic 2-rank
  reduction time (the join takes 7.4 us when both ranks are ready); the excess is the gate rank waiting for
  the SSM chain, and it grows with batch because the SSM chain does (scan, conv, x_proj on 2x channels).
  Section 3.5 (layer segments) quantifies it per role.
- **Shared inefficiencies (both arms).** cuBLAS picks `gemmSN_TN_kernel` for TP-4's 8x1280 by 1280x192 x_proj
  (17.1 us for 0.5 MB of weights; the split's 2x larger x_proj runs in 12.7 us); every in_proj/out_proj GEMM
  carries a `splitKreduce_kernel` (2.3-4.1 us); the strided copy before the scan costs 6.1-7.5 us per layer;
  the 13 MB in_proj GEMM reaches 440-530 GB/s of the V100's 900. None of these is specific to the split.

### 3.5 Layer segments (steps cut at the pre-mixer norm kernel; mean per layer, rank 0; `layer_segments.csv`)

| | B=1 TP-4 | B=1 SSM role | B=1 gate role | B=8 TP-4 | B=8 SSM role | B=8 gate role | B=64 TP-4 | B=64 SSM role | B=64 gate role |
|---|---|---|---|---|---|---|---|---|---|
| layer span, us | 86.0 | 97.6 | 93.3 | 119.1 | 126.8 | 120.0 | 151.1 | 199.1 | 187.7 |
| kernels outside collectives, us | 69.3 | 78.9 | 50.9 | 100.7 | 103.2 | 66.4 | 117.9 | 147.0 | 97.4 |
| of which GEMM, us | 49.2 | 59.4 | 42.0 | 79.8 | 82.3 | 58.8 | 87.8 | 109.1 | 88.9 |
| of which scan + conv, us | 8.0 | 7.8 | 0 | 8.8 | 9.2 | 0 | 16.7 | 25.7 | 0 |
| inside collectives, us (launches) | 11.8 (2) | 13.9 (3) | 40.2 (2) | 12.6 (2) | 17.6 (3) | 50.4 (2) | 27.8 (2) | 47.1 (3) | 88.2 (2) |
| launches per layer | 12 | 12 | 6 | 13 | 14 | 8 | 12 | 12 | 6 |

Under rotation each rank alternates the two roles, so a rank's step is 32 SSM-role layers plus 32 gate-role
layers, and the gate-role layer lasts as long as its partner's SSM-role layer because the gate rank waits in
the PRODUCT join (its own kernels take 51 / 66 / 97 us, the rest of its 40 / 50 / 88 us "collective" time is
that wait). The split's critical path per layer is therefore the SSM-role layer: +11.6 us (+13 %) at B=1,
+7.7 us (+6 %) at B=8, +48 us (+32 %) at B=64 against the TP-4 layer, of which the third collective costs
+2 / +5 / +19 us (the last figure includes skew between the two SSM ranks), the GEMMs +10 / +2.5 / +21 us (the
duplicated out_proj, offset at B=8 by the split's better x_proj kernel) and scan + conv 0 / +0.4 / +9 us.

## 4. Optimisations, ranked by the decode time they recover (per step, 64 layers, from section 3)

| # | change | arm | per layer | per step at B=8 | notes |
|---|---|---|---|---|---|
| 1 | custom all-reduce for the pair PRODUCT and role SUM (done 2026-12-26) | split | -89 us | -5.7 ms | measured by the quick A/B: ITL 11.1 -> 5.4 ms at c=1 |
| 2 | fused SSM-parameter kernel: x_proj matvec + its all-reduce + dt_proj + softplus + the strided copy in one kernel (x_proj is 0.5-1 MB, dt_proj 0.4-0.8 MB, operands B x 192) | both | TP -28 us, split SSM layer -20 us | TP -1.8 ms (22 %), split -0.65 ms (8 %) | removes 4-5 launches and one all-reduce latency per layer; the biggest single item at low concurrency and it favours TP-4 |
| 3 | TP-style out_proj sharding after the join: each pair rank multiplies its d_inner/4 quarter, one 4-way custom all-reduce over TP replaces the 2-way role SUM | split | -10 us (27.7 -> ~15.6 GEMM, +3 us collective) | -0.65 ms (8 %); at B=64 about -1 ms | removes H2 and gives the idle gate rank half of the out_proj; out_proj weight bytes back to TP-4's |
| 4 | a small-M GEMV/GEMM path for the projections (hand-written fp16 GEMV or pinned cuBLASLt algorithms for M <= 16): no `splitKreduce`, no `gemmSN_TN`, in_proj at >= 700 GB/s | both | TP -20 us, split -15 us | TP -1.3 ms (16 %), split -1.0 ms (12 %) | cuBLAS heuristics on Volta leave 30-50 % on the table at M = 1-8 |
| 5 | fuse residual add + RMSNorm (and TP-4's output copy) into the reducing kernel's epilogue, one block per token row | both | -5 to -7 us | -0.35 to -0.45 ms (5 %) | the custom all-reduce already owns the output buffer in the split |
| 6 | keep the token-major layout through dt_proj and the scan (no `unrolled_elementwise` strided copy) | both | -7 us | -0.45 ms (5 %) | part of item 2 if that is built |
| 7 | fuse SiLU and the join's input copy into the PRODUCT all-reduce (gate rank contributes raw z) | split | -8 us on the gate layer | ~0 on the critical path | the gate rank idles anyway; only worth it after items 2-3 shorten the SSM chain |
| 8 | fp16 SSM state (`--mamba-ssm-cache-dtype float16`) | both | B=64: TP -5 us, split -9 us | TP -0.3 ms, split -0.6 ms at B=64 | halves H3's traffic; needs a numerical check |

What stays after items 2-6: the SSM-role chain is still one scan and one conv on 2x channels plus one extra
collective per layer, i.e. the split's floor is TP-4's step plus about 64 x (scan + conv width penalty + ~7 us):
near parity at B <= 8, 10-15 % behind at B = 64 instead of 26 %, in exchange for the 2x SSM-state capacity per
rank that rotation keeps (sweep plan section 9). Item 2 moves TP-4 more than the split, so the ratio only
improves through items 3, 7 and the width effects; the absolute ITL of both arms improves through 2, 4, 5, 6.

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
