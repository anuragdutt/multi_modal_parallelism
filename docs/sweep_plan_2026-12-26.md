# Plan: TP-4 vs SSM/gate split, four models, SpecBench concurrency sweep (ai-orion, fp16)

Status: **approved and running** (decisions 2026-12-26: ignore_eos, option A with 960 requests per level, three layouts
including Hazem's fixed-role `split2p2`; V100 results stand on their own, no A6000 comparison). Tooling: `profiling/`
(Python only, one process per step, see `profiling/README.md`). Written after the split landed for Nemotron-H and
Qwen3.5 (`docs/sg_hybrid_implementation.md`).

## 1. What is measured

| axis | values |
|---|---|
| models | `state-spaces/mamba-2.8b-hf`, `ai21labs/Jamba-v0.1`, `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, `Qwen/Qwen3.5-35B-A3B` |
| layouts | `tp4` (stock TP), `split2p2rot` (2 SSM + 2 gate, roles rotate per mixer), `split2p2` (same, fixed roles; needed to isolate the rotation effect on cache slots) |
| concurrency | 1, 2, 4, 8, 16, 32, 64, 128, 256 |
| dataset | AIPerf `--public-dataset spec_bench` (480 single-turn SpecBench prompts: writing, reasoning, math, coding; the NVIDIA tutorial setup) |
| client metrics (AIPerf) | TTFT, inter-token latency, request latency (avg, p50, **p95**, p99), request throughput, output token throughput, output tokens per request |
| server metrics (AIPerf scrapes `/metrics` during every level) | `vllm:kv_cache_usage_perc` (mean, max), `vllm:num_requests_running/waiting`, `vllm:num_preemptions`, prefix-cache hits |
| cache capacity ("SSM cache slots") | per (model, layout): `GPU KV cache size` in tokens and `Maximum concurrency` from the engine, attention block size, per-rank KV-cache groups, blocks per group, Mamba layers owned and Mamba state bytes per sequence (probe `scripts/sg/cache_slots.py`) |
| precision | float16 everywhere (V100; `MMP_DTYPE`). Nemotron keeps vLLM's default fp32 Mamba state on both arms (like for like) |

The cache-slot argument: under rotation each SSM rank owns half of the Mamba layers at a double-width state slice, so
the per-sequence state footprint per rank equals TP's while gate ranks hold none; fixed roles put all layers on the
same two ranks. The probe plus `kv_cache_usage_perc` at each concurrency show slots available vs used per layout.

## 2. Methodology (Hazem's AIPerf setup, reproduced)

Client, exactly his flags (`handover/hazem/launch/jamba-sg-tp.experiment.sh`):

```
aiperf profile --model <id> --url http://127.0.0.1:8000 --endpoint-type completions --streaming \
  --public-dataset spec_bench --concurrency <c> --osl 128 --extra-inputs temperature:0 min_tokens:1 \
  --request-count 960 --ui simple --output-artifact-dir results/bench/spec_bench_<layout>_<model>_<ts>_c<c>
```

- `--osl 128` caps max_tokens at 128 (his cap; outputs stop earlier at EOS, `min_tokens:1`). This is **not**
  `ignore_eos` (the 2026-12-21 note said ignore_eos; Hazem's methodology did not use it). Decision point D1 below.
- 960 requests per concurrency level = two passes over the 480 prompts, as his comment says.
- One server launch per (model, layout); the nine levels run against it in ascending order, each level its own
  AIPerf invocation (per-level artifacts, resumable), no prefix-cache reset between levels (as his runs).
- Warm-up: 8 requests before the first level (`--warmup-request-count 8` on level 1 only). His scripts had none;
  the c=1 level would otherwise absorb kernel warm-up. Noted as the one client-side deviation.

Server (his: `vllm serve <model> --dtype float16 --tensor-parallel-size 4 --enable-expert-parallel --enforce-eager
[+ SG flags]`, defaults otherwise), ours per `scripts/sg/serve.sh`:

| setting | value | reason |
|---|---|---|
| dtype | float16 | user; V100 |
| TP | 4 (`tp4`), 4 = 2+2 (`split2p2`, `split2p2rot`) | |
| CUDA graphs | on (`EAGER=0`, vLLM default `FULL_AND_PIECEWISE`) | user decision 2026-12-21 ("use CUDA graphs wherever possible"); Hazem ran eager. Verified today on both hybrids. |
| EP | on for Jamba (his), Nemotron, Qwen3.5 (user decision); n/a for Mamba-2.8B | |
| prefix caching | vLLM default (on), no resets | his default |
| `max_num_seqs` | 256 | must admit c=256 |
| `max_model_len` | 4096; **2048 for Jamba** (24 GiB of weights per 32 GB card) | SpecBench prompts are short (mean 55, p99 ~100 tokens) |
| `gpu_memory_utilization` | 0.90; **0.95 for Jamba** | |
| NCCL | P2P on (NVLink; env.sh) | guppy's `NCCL_P2P_DISABLE=1` was a guppy-only workaround |
| host | orion hold job (4x V100, **8 CPUs**, 62.5 GB) | |

## 3. Execution

`python -m profiling.sweep --model <id>` per model (launched through `hpc/orion/on_orion.sh` from a login-node
`nohup`), in the order Mamba-2.8B, Nemotron, Qwen3.5, Jamba (cheap first, Jamba last because it is the
slowest and the only one with a memory risk), per layout: start server -> capture capacity lines -> probe-free
levels 1..256 -> stop server. Then `python -m profiling.cache_slots` once per (model, layout) in eager mode (per-rank
groups, blocks, state bytes, sequence slots). Finally `python -m profiling.analyze` writes
`results/sweeps/spec_bench_v100/analysis/{runs.csv, improvement.csv, report.md, <model>.png}`. Every level is skipped if its artifact exists, so the
chain can be restarted after a failure or the 7-day job rollover without repeating work.

Progress is visible in `logs/sweep_*.log`; I check it periodically and report.

## 4. Time estimate

Per-request latency at c=1 (TTFT + ~110 output tokens x ITL), estimated from today's V100 runs (Mamba-2.8B measured:
ITL 6.8 ms, TTFT 0.19 s) and active-parameter scaling for the others; AIPerf time per level = max(960 x L / c,
960 x 110 tokens / peak throughput):

| model | L at c=1 | AIPerf, 9 levels, one layout | startups (graph compile, first per layout) |
|---|---|---|---|
| Mamba-2.8B | ~0.9 s | ~30 min | ~4 min |
| Nemotron 3 Nano | ~2.8 s | ~90 min | 13 / 23 / 23 min (measured today) |
| Qwen3.5-35B-A3B | ~3.0 s | ~100 min | 11 / 17 / 17 min (measured today) |
| Jamba-v0.1 | ~4.5 s | ~150 min | ~12 min each (not yet measured in graph mode) |

| option | content | estimate |
|---|---|---|
| **A** (requested): Hazem's 960 requests per level, 3 layouts | 4 models x 3 layouts x 9 levels, 103,680 requests | **~24 h** (AIPerf ~18 h + startups ~2.5 h + probes ~0.8 h + 10% slack) |
| A2: same, 2 layouts (`tp4`, `split2p2rot`) | 69,120 requests | ~16 h |
| **B**: scaled requests per level (64 at c=1,2; 96 at 4; 128 at 8; 256 at 16; 480 at >=32), 3 layouts | 16,704 requests | ~5.5 h |
| B2: scaled, 2 layouts | | ~4 h |

The c=1 and c=2 levels dominate option A (960 sequential requests at 3-5 s each for the big models). Option B keeps
Hazem's flags and the full set of levels and changes only the request count at low concurrency, where the per-request
statistics converge long before 960 samples; the high-concurrency levels keep the full 480-prompt pass.

The current hold job (112409) ends 2026-12-31 06:46 UTC; the chained job takes over the same node but running
processes die at the boundary. Any option fits before then if started by 2026-12-29.

## 5. Risks and caveats

- **8 CPUs in the hold job.** vLLM (API server, engine, 4 workers) and the AIPerf client share them. At c >= 128
  the client may become the bottleneck (visible as TTFT p99 inflation with flat GPU utilisation). Mitigation:
  record CPU load per level; if it shows, rerun the top levels after resubmitting the hold with
  `hpc/orion/hold.sbatch` (16 CPUs) at the next rollover.
- **Jamba on 32 GB cards**: 24 GiB of weights per GPU leaves ~5 GB for cache; `max_model_len 2048`,
  `gpu_memory_utilization 0.95`. If the split's SSM ranks run out of memory at 256, the level is recorded as failed
  and the sweep continues.
- **fp16 vs Hazem's/guppy's numbers**: the V100 numbers are a self-contained comparison (TP-4 vs split on the same
  hardware), not comparable in absolute terms with his A6000 results.
- **Startup time** is dominated by torch.compile (11-23 min for the hybrids); it is excluded from the metrics but
  included in the wall-clock estimate.

## 6. Decisions needed before launch

- D1: output cap. Hazem's `--osl 128` + `min_tokens:1` (outputs <= 128, stop at EOS) **or** `ignore_eos:true`
  (exactly 128 tokens per request, uniform load). Default if no answer: Hazem's.
- D2: option A (24 h), A2 (16 h), B (5.5 h) or B2 (4 h). Default if no answer: A, as requested.
- D3: layouts: include `split2p2` (fixed roles) to isolate the rotation effect on cache slots, or only `tp4` vs
  `split2p2rot`. Default: include.

## 7. Deliverables

- `results/bench/spec_bench_<layout>_<model>_<ts>_c<c>/` per level: AIPerf exports (json/csv/console), server
  config, `kv_capacity.json`, server metrics export (KV usage time series).
- `results/sweep_2026-12/summary.{csv,md}`: one row per (model, layout, concurrency) with all metrics and the
  cache-capacity columns; TP-vs-split ratio tables; cache-slot table per layout from the probe.
- A write-up in `docs/` with the figures and the cache-slot analysis.

## 8. First finding during execution (2026-12-26, Mamba-2.8B, graph mode)

At c=1 the 2+2 rotated split reached 86 output tok/s against 187 for TP-4 (ITL 11.1 vs 4.7 ms; TTFT p50 58 vs
78 ms), the reverse of Hazem's eager A6000 result and of the eager smoke test on these V100s (split 128 vs TP 86
tok/s). The server logs explain the difference: on orion's NVLink mesh the TP-4 server runs its 128 per-step
all-reduces through vLLM's custom all-reduce kernel inside the CUDA graph ("Registering 260 cuda graph addresses"),
while the split's PRODUCT join and role-group SUM go through pynccl (only 4 custom-all-reduce addresses registered:
the non-mixer collectives). The custom all-reduce implements SUM over the whole TP group only, so the split cannot
use it as written. guppy's broken PCIe peer-to-peer had hidden this: there both arms used NCCL.

Consequences: (1) the sweep stays as agreed (TP with its production collective path vs the split as implemented);
(2) a control arm `tp4-nccl` (stock TP with `--disable-custom-all-reduce`) is available in `profiling/config.py` to
quantify how much of the gap is the collective backend rather than the placement; it is not run unless requested;
(3) a custom-all-reduce-class kernel for the pair PRODUCT and the role SUM is the obvious optimisation for the split
on NVLink hardware (the "kernel optimisations" phase).

## 9. Interim result: Mamba-2.8B complete (2026-12-26 08:16 UTC, 27 cells)

Full tables: `results/sweeps/spec_bench_v100/analysis/report.md` (interim run of `profiling.analyze`).

| c | TP-4 tok/s | split2p2rot tok/s (vs TP) | split2p2 tok/s (vs TP) | TP-4 ITL ms | rot ITL ms | TP-4 p95 req s | rot p95 req s |
|---|---|---|---|---|---|---|---|
| 1 | 186.5 | 86.1 (0.46x) | 84.0 (0.45x) | 4.74 | 11.12 | 0.69 | 1.52 |
| 4 | 528.6 | 263.0 (0.50x) | 238.8 (0.45x) | 6.12 | 13.98 | 1.08 | 2.11 |
| 16 | 1523.6 | 769.2 (0.50x) | 709.3 (0.47x) | 7.70 | 18.27 | 1.75 | 3.35 |
| 64 | 2601.0 | 1514.7 (0.58x) | 1320.5 (0.51x) | 14.75 | 36.21 | 4.44 | 7.96 |
| 256 | 3085.5 | 1859.1 (0.60x) | 1855.2 (0.60x) | 51.63 | 91.52 | 10.62 | 20.15 |

- Throughput and ITL: the split delivers 0.45-0.60x of TP-4 at every level; the gap is the per-step collective
  cost (section 8: custom all-reduce inside the TP-4 graph vs NCCL for the split's PRODUCT and SUM; Mamba-2.8B has
  64 mixers per step, so this dominates). TTFT is the one metric where the rotated split is ahead at most levels
  (+3 to +37% on the mean up to c=128).
- **Cache slots (the rotation argument holds):** `kv_cache_size_tokens` is 37.3 M for TP-4, 36.1 M for the rotated
  split (0.97x) and 17.9 M for Hazem's fixed-role split (0.48x). Fixed roles put all 64 Mamba states on the two SSM
  ranks at double width; rotation gives every rank 32 layers at double width, i.e. TP's footprint, while gate ranks
  of the fixed split sit idle. The per-rank probe (`cache_slots.py`, run at the end of the campaign) gives the
  same picture in sequence slots.

## 10. Campaign stopped at Nemotron (2026-12-26 11:16 UTC): the fused-MoE kernel runs on CUDA cores on Volta

The Nemotron 3 Nano TP-4 server produced 5.2 output tok/s at concurrency 1 (192 ms per token, 325 requests in
2.5 h) with all four V100s at 100 % utilisation and full CUDA graphs captured, i.e. GPU-bound on kernel time:
one level would have taken 7.4 h, the three Nemotron layouts about 40 h, more than the hold job has left.
The operator stopped `run_campaign` and the sweep at 11:16 UTC (both logs carry the note; the partial c=1 level
restarts on resume). Mamba-2.8B (section 9) is complete and unaffected.

Cause, measured with `profiling/moe_kernel_check.py` on one idle V100 (Tesla V100-SXM2-32GB, Triton 3.6.0,
`results/kernels/`): Triton 3.x has no tensor-core lowering for compute capability 7.0, so `tl.dot` compiles
to fp32 FMAs (PTX of a plain Triton GEMM: 0 `mma`, 512 `fma.f32`;
2.3 TFLOP/s against 5.6 for cuBLAS at M=16). vLLM's `fused_moe_kernel`, which the 23 MoE layers
of Nemotron (128 experts, top-6, 32 local experts per EP rank) go through, therefore moves
14 GB/s of expert weights at one token (13.0 ms per layer,
300 ms per decode step) where a plain cuBLAS loop over the same six experts moves
121 GB/s (1.5 ms per layer). The gap widens with batch size
(8.8x at 1 token, 46x at 256). The same kernel serves Qwen3.5-35B-A3B and Jamba, and the Triton attention
backend (`kernel_unified_attention`) and the FLA chunked GDN kernels also use `tl.dot`; Mamba-2.8B was unaffected
because Mamba-1 runs CUDA selective-scan and conv kernels.

Consequences for the V100 campaign:

- The three MoE hybrids cannot be measured meaningfully on V100 with the stock Triton MoE path: the step
  time is the MoE kernel, not the parallelism (the SSM collectives would be ~1 % of it).
- Decision needed (user): (a) drop the MoE models from the V100 campaign and run them on an Ampere/Hopper
  box (guppy's A6000s when free; AI-cluster H100 nodes when the queue allows), (b) replace them on V100 with
  dense hybrids that exercise the same mixer families (Nemotron-H-8B for Mamba-2; a dense Qwen3.5 for GDN)
  or (c) add a cuBLAS expert loop as the MoE backend for compute capability 7.x in the fork (both arms,
  about 9x better than the Triton kernel at one token, still 34 ms per step for Nemotron).
- Recommendation: (b) for the V100 results now, (a) for the MoE models later.

## 11. Custom all-reduce for the split: quick A/B on Mamba-2.8B (2026-12-26 12:38-12:57 UTC)

Run tag `spec_bench_v100_car_quick`: the three layouts at concurrency 1, 8 and 64 with 240 requests per level
(8 warm-up), everything else as in the campaign; servers now log `['CUSTOM', 'PYNCCL']` for `mamba_pair:0` and
`mamba_branch:0`. "old" = the campaign of section 9 (PyNCCL for the split's collectives, 960 requests per level).

| c | layout | out tok/s | old | ITL ms | old | request p95 s | old | tok/s vs TP-4 | old |
|---|---|---|---|---|---|---|---|---|---|
| 1 | tp4 | 186 | 187 | 4.74 | 4.74 | 0.69 | 0.69 | 1.00x | 1.00x |
| 1 | split2p2rot | 168 | 86 | 5.44 | 11.12 | 0.82 | 1.52 | 0.90x | 0.46x |
| 1 | split2p2 | 163 | 84 | 5.48 | 11.29 | 0.82 | 1.54 | 0.87x | 0.45x |
| 8 | tp4 | 897 | 892 | 7.05 | 7.11 | 1.42 | 1.34 | 1.00x | 1.00x |
| 8 | split2p2rot | 820 | 486 | 7.58 | 14.72 | 1.65 | 2.45 | 0.91x | 0.54x |
| 8 | split2p2 | 782 | 442 | 7.73 | 16.07 | 1.69 | 2.59 | 0.87x | 0.50x |
| 64 | tp4 | 2561 | 2601 | 14.34 | 14.75 | 3.76 | 4.44 | 1.00x | 1.00x |
| 64 | split2p2rot | 1680 | 1515 | 20.84 | 36.21 | 5.93 | 7.96 | 0.66x | 0.58x |
| 64 | split2p2 | 1737 | 1321 | 22.51 | 41.92 | 7.56 | 8.27 | 0.68x | 0.51x |

- The collective backend was most of the gap at low concurrency: per decode step the split's 160 two-rank
  collectives cost 11.12 - 5.44 = 5.7 ms on PyNCCL and about 0.7 ms on the custom kernel (TP-4's 128 four-rank
  ones are inside its 4.74 ms). TP-4 reproduces within 1-2 % between the two runs.
- At c = 64 the split still loses a third: ITL 20.8 vs 14.3 ms. That is the per-layer cost of the SSM role's
  doubled channel width (state traffic, conv, x_proj, dt_proj on 2560 channels) and the duplicated out_proj,
  i.e. hypotheses H2 and H3 of `docs/decode_kernel_study_2026-12-26.md`; the traces quantify them. TTFT at 64 is
  not comparable between the two runs (240 requests = four rounds, dominated by the opening burst).
- Rotation vs fixed roles is within noise at these request counts; the full rerun (`spec_bench_v100_car`, 960
  per level, all nine levels) decides.

## 12. Mamba-2.8B rerun with the custom all-reduce, all nine levels (2026-12-26 13:14-15:05 UTC)

Run tag `spec_bench_v100_car`: the campaign procedure of section 2 unchanged (three layouts, 960 requests per
level, ignore_eos, CUDA graphs, 8 warm-up requests), with the split's pair PRODUCT and role SUM on the IPC custom
all-reduce. "before" = section 9 (PyNCCL for the split's collectives). Full cell-by-cell table:
`results/sweeps/spec_bench_v100_car/analysis/compare_spec_bench_v100.md`; charts and improvement tables:
`results/sweeps/spec_bench_v100_car/analysis/`.

| c | TP-4 tok/s | rot tok/s (vs TP, before) | fixed tok/s (vs TP, before) | TP-4 ITL ms | rot ITL ms (before) | TP-4 req p95 s | rot req p95 s (before) |
|---|---|---|---|---|---|---|---|
| 1 | 186 | 168 (0.90x, 0.46x) | 164 (0.88x, 0.45x) | 4.74 | 5.44 (11.12) | 0.69 | 0.79 (1.52) |
| 2 | 275 | 247 (0.90x, 0.51x) | 234 (0.85x, 0.47x) | 6.16 | 7.24 (13.44) | 0.95 | 1.08 (1.89) |
| 4 | 531 | 467 (0.88x, 0.50x) | 446 (0.84x, 0.45x) | 6.11 | 7.27 (13.98) | 1.07 | 1.25 (2.11) |
| 8 | 896 | 838 (0.94x, 0.54x) | 797 (0.89x, 0.50x) | 7.10 | 7.55 (14.72) | 1.33 | 1.59 (2.45) |
| 16 | 1,529 | 1,238 (0.81x, 0.50x) | 1,187 (0.78x, 0.47x) | 7.73 | 9.31 (18.27) | 1.76 | 2.39 (3.35) |
| 32 | 2,019 | 1,536 (0.76x, 0.53x) | 1,458 (0.72x, 0.49x) | 10.59 | 14.86 (26.02) | 2.78 | 4.09 (5.16) |
| 64 | 2,672 | 1,816 (0.68x, 0.58x) | 1,792 (0.67x, 0.51x) | 14.42 | 23.61 (36.21) | 4.47 | 7.18 (7.96) |
| 128 | 2,961 | 1,961 (0.66x, 0.55x) | 1,981 (0.67x, 0.52x) | 23.53 | 39.94 (59.96) | 6.59 | 10.89 (13.67) |
| 256 | 3,096 | 2,000 (0.65x, 0.60x) | 2,030 (0.66x, 0.60x) | 50.81 | 75.91 (91.52) | 10.61 | 16.19 (20.15) |

- Output throughput of the rotated split against TP-4: 0.88-0.94x up to concurrency 8 (0.45-0.54x before),
  0.81x at 16, 0.76x at 32, 0.65-0.68x from 64 on (0.58-0.60x before). TP-4 reproduces within 1-3 % across
  the two runs (c = 128: 2,961 vs 3,045 tok/s is the largest deviation).
- Inter-token latency of the rotated split: 5.4 ms at c = 1 (TP-4 4.7), 7.3-7.6 ms up to c = 8 (TP-4 6.1-7.1),
  then the width effects of the kernel study take over: 23.6 ms vs 14.4 at c = 64, 75.9 vs 50.8 at c = 256.
- Request latency p95 improved at every level against the PyNCCL run (e.g. 0.79 vs 1.52 s at c = 1, 7.2 vs
  8.0 s at c = 64); TTFT p50 of the split is now above TP-4's at c >= 32 (the faster decode admits more work
  between prefills; the join of prefill chunks above 8 MB still falls back to PyNCCL, `max_size`).
- Rotated vs fixed roles: the rotated split is 2-5 % ahead up to c = 32 and equal within noise above; its
  cache capacity is 36,864,000 tokens against 18,337,792 for fixed roles and
  37,318,656 for TP-4 (server records; per-rank slots in `cache_slots.json` of each layout).
  Per rank (eager probe, `cache_slots.json`): TP-4 holds all 64 Mamba states at quarter width, 0.046 MiB per
  sequence and layer, 9,293 sequence slots; the rotated split holds 32 states at half width, 0.093 MiB per
  sequence and layer, the same 2.97 MiB per sequence and 9,165 slots (0.99x); the fixed split keeps all 64
  half-width states on its two SSM ranks, 5.94 MiB per sequence, 4,572 slots (0.49x).
- Where the remaining gap comes from, kernel by kernel, and what recovers it:
  `docs/decode_kernel_study_2026-12-26.md` (sections 3-4).

## 13. V100 campaign continued with dense hybrids (user decision 2026-12-27: option b of section 10)

The MoE hybrids leave the V100 campaign (to be run on an Ampere/Hopper box later); the same mixer families are
measured with dense models under the custom all-reduce tag `spec_bench_v100_car`, so the V100 set is Mamba-1,
Mamba-2 and GDN with one collective backend:

| model | role | layers | weights | notes |
|---|---|---|---|---|
| `state-spaces/mamba-2.8b-hf` | Mamba-1 | 64 Mamba | 5.3 GiB | complete (section 12) |
| `nvidia/Nemotron-H-8B-Base-8K` | dense Mamba-2 hybrid | 24 Mamba-2 (128 heads x 64, d_state 128, 8 groups) + 24 MLP + 4 attention | 15.1 GiB bf16, served fp16 | `NemotronHForCausalLM`, the class the SG fixture tests used |
| `Qwen/Qwen3.5-9B` | dense GDN hybrid | 24 GDN (32 value heads x 128, 16 key heads) + 8 attention | 18.0 GiB | `Qwen3_5ForConditionalGeneration` served on text prompts; the size-class match to Nemotron-H-8B (the 27B dense exists as a heavier point) |

Procedure unchanged (section 2): three layouts, nine levels, 960 requests per level, ignore_eos, CUDA graphs,
max_model_len 4096, max_num_seqs 256, gpu_memory_utilization 0.90, no EP (dense). Order: Nemotron-H-8B, then
Qwen3.5-9B; cache probes and the analysis follow in `run_campaign`. Known V100 caveat for both arms: the Triton
attention kernel and the FLA chunk kernels (GDN prefill) run on CUDA cores (section 10), which lengthens
prefill/TTFT equally for TP-4 and the split; decode kernels (Mamba-2 SSU, GDN fused recurrent) are elementwise.

## 14. Dense hybrids on V100, results (2026-12-27 07:40-14:19 UTC, tag `spec_bench_v100_car`, 54 cells, 0 failures)

Same procedure as section 12; servers log `['CUSTOM', 'PYNCCL']` for the TP group and the split's pair and
role groups. Startup per server 11-23 min (torch.compile of the hybrid models; CUDA graph capture itself ~10 s).

### Nemotron-H-8B-Base-8K (dense Mamba-2 hybrid: 24 Mamba-2 + 24 MLP + 4 attention layers)

| c | TP-4 tok/s | rotated split tok/s (vs TP) | fixed split tok/s (vs TP) | TP-4 ITL ms | rotated ITL ms | TP-4 req p95 s | rotated req p95 s |
|---|---|---|---|---|---|---|---|
| 1 | 135 | 113 (0.84x) | 111 (0.83x) | 6.95 | 8.38 | 0.98 | 1.19 |
| 2 | 228 | 197 (0.86x) | 192 (0.84x) | 8.04 | 9.42 | 1.16 | 1.41 |
| 4 | 425 | 361 (0.85x) | 352 (0.83x) | 8.42 | 9.95 | 1.34 | 1.63 |
| 8 | 739 | 612 (0.83x) | 602 (0.81x) | 9.53 | 11.47 | 1.64 | 2.10 |
| 16 | 1209 | 935 (0.77x) | 922 (0.76x) | 11.26 | 15.30 | 2.23 | 3.00 |
| 32 | 1669 | 1258 (0.75x) | 1229 (0.74x) | 16.56 | 22.40 | 3.50 | 5.01 |
| 64 | 2046 | 1497 (0.73x) | 1438 (0.70x) | 26.95 | 38.55 | 5.61 | 8.62 |
| 128 | 2465 | 1660 (0.67x) | 1631 (0.66x) | 41.61 | 64.17 | 9.21 | 13.58 |
| 256 | 2863 | 1874 (0.65x) | 1864 (0.65x) | 66.27 | 105.38 | 12.15 | 21.12 |

Cache capacity (server `kv_cache_size_tokens`, hybrid KV + Mamba state): TP-4 1,605,632, rotated split
1,581,056 (0.98x), fixed split 980,480 (0.61x).
Per rank (probe): TP-4 holds 24 Mamba-2 states at quarter width (1.06 MB per sequence and layer, 25.6 MB per
sequence), the rotated split 12 states at half width (2.13 MB, the same 25.6 MB per sequence), the fixed
split's SSM ranks 24 states at half width (51 MB per sequence) and its gate ranks none.

### Qwen3.5-9B (dense GDN hybrid: 24 GDN + 8 attention layers)

| c | TP-4 tok/s | rotated split tok/s (vs TP) | fixed split tok/s (vs TP) | TP-4 ITL ms | rotated ITL ms | TP-4 req p95 s | rotated req p95 s |
|---|---|---|---|---|---|---|---|
| 1 | 109 | 103 (0.95x) | 103 (0.95x) | 8.54 | 8.96 | 1.26 | 1.37 |
| 2 | 185 | 172 (0.93x) | 169 (0.91x) | 9.84 | 10.61 | 1.54 | 1.73 |
| 4 | 338 | 306 (0.91x) | 302 (0.89x) | 10.47 | 11.50 | 1.80 | 2.09 |
| 8 | 590 | 516 (0.88x) | 508 (0.86x) | 11.62 | 13.21 | 2.24 | 2.78 |
| 16 | 942 | 784 (0.83x) | 786 (0.83x) | 14.09 | 17.86 | 3.15 | 4.08 |
| 32 | 1327 | 1064 (0.80x) | 1062 (0.80x) | 19.72 | 25.21 | 5.03 | 6.67 |
| 64 | 1674 | 1272 (0.76x) | 1262 (0.75x) | 31.41 | 41.91 | 8.32 | 11.32 |
| 128 | 1910 | 1418 (0.74x) | 1402 (0.73x) | 50.63 | 70.90 | 12.78 | 17.12 |
| 256 | 2104 | 1517 (0.72x) | 1516 (0.72x) | 86.57 | 122.86 | 16.71 | 23.62 |

Cache capacity: TP-4 1,711,010, rotated split 1,560,576
(0.91x), fixed split 1,316,571 (0.77x). Per rank: GDN state 0.54 MB per
sequence and layer at quarter width (TP-4, 24 layers) vs 1.08 MB at half width (rotated, 12 layers); 13.0 MB
per sequence in both.

### Reading

- Same shape as Mamba-2.8B (section 12): the rotated split is closest to TP-4 at low concurrency (Nemotron-H
  0.84x, Qwen3.5-9B 0.95x, Mamba-2.8B 0.90x at c = 1) and settles at 0.65-0.72x from c = 128 on, where the
  SSM-role width effects of the kernel study (state traffic, scan on twice the heads, duplicated out_proj)
  dominate. The GDN model sits closest to TP-4 because its gated-delta recurrence is a smaller share of the step
  than Nemotron-H's Mamba-2 layers (128 heads x 64 x d_state 128, 1.06 MB of state per sequence and layer).
- Rotated vs fixed roles: equal throughput within 1-4 % everywhere; the fixed split pays in capacity
  (0.61x for Nemotron-H, 0.77x for Qwen3.5-9B, 0.49x for Mamba-2.8B), the rotated split keeps 0.91-0.99x of
  TP-4's.
- TTFT p50 of the split is below TP-4's up to c = 16-32 and above it at the top levels, as for Mamba-2.8B.
- The probe's `mamba_sequence_slots` field is Mamba-1 arithmetic (blocks x block_size / max_model_len); for the
  hybrid models each block is one layer's state of one sequence, so slots per rank = blocks / SSM layers per rank
  (Nemotron-H: 254 TP-4 vs 248 rotated; Qwen3.5-9B: 226 vs 224). The server capacity above is the comparable
  figure.
