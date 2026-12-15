# Agent D — What Hazem validated and measured for the SSM/gate split (evidence report)

Scope: result files, validation harness, logs and benchmark artifacts copied from his container and home directory, cross-referenced with the committed e2e test on `hazem/switch-ssm-gate`. Everything below was read locally; no board or container was contacted. Statements that go beyond what a file literally says are marked "(inference)".

Paths used:
- `A` = `/home/pace/.claude/jobs/648f5647/tmp/hazem/validation/mnt/data/`
- `B` = `/home/pace/.claude/jobs/648f5647/tmp/hazem/validation/jsv/tmp/jamba-sg-validation/`
- `C` = `/home/pace/.claude/jobs/648f5647/tmp/hazem/home/`
- `D` = `git -C /tmp/pace-vllm-fork show hazem/switch-ssm-gate:tests/v1/e2e/general/test_mamba_sg_parallel.py` (read-only)

Time zones: file mtimes below are the copy's local zone (-0500, EST). vLLM log lines and AIPerf timestamps are UTC (container clock); e.g. the Jamba harness logs at 20:40–20:44 UTC are the 15:40–15:44 EST mtimes.

## Executive summary

1. **What exists.** Six JSON result files in `A` (Nov 29, Nov 29, Nov 29, Nov 29, Nov 30, Dec 6) plus the Nov 21–22 bring-up directory `A/mamba-logits-BBiTFG/` (10 bf16 logit dumps, 9 comparison JSONs, 9 server responses, one offline request); a four-run Jamba validation harness in `B` (Nov 29); one completed AIPerf run under `C/jamba-sg-tp-speedbench/artifacts/…192313Z` (Dec 6–10; the sibling `…192240Z` directory is empty); two launch scripts; four patches of the old PyTorch prototypes. The vLLM side is two commits, `b84a237` (Nov 30, "Support split gate and SSM parallelism for Mamba and Jamba") and `55ce7fb` (Dec 1, "Rotate Mamba gate and SSM roles across tensor-parallel ranks"), both authored/signed "Anurag Dutt <anurag2709@gmail.com>", trailer "Assisted-by: OpenAI Codex", on top of upstream `3034c8d` (Jul 15 2026).
2. **Mamba-2.8B correctness: validated, decisively in fp32.** Split vs TP logits RMSE 3.9e-6 to 6.8e-6 (relative ~2–3e-7) for every layout 1+1, 1+2, 2+1, 2+2 against TP1, TP2 and TP4 (`A/fp32-mamba-jamba-tp-rmse.json`, `A/mamba-asymmetric-split-rmse.json`). In bf16 the split differs from TP by RMSE 0.09–0.13 (relative 0.4–0.6 %, max |Δ| 0.5–0.57) with 17–18 of 18 greedy tokens equal; the 1+1 split under CUDA graphs is as close as eager (`A/mamba-sg-validation.json`).
3. **Jamba-v0.1 correctness: validated in fp32, inconclusive on bf16 alone.** fp32 1+1 (TP2) and 2+2 (TP4) vs TP1/2/4: RMSE 5.8e-6 to 8.0e-6. bf16 2+2 vs TP4 (eager and CUDA graphs, prefix caching on, 2208-token prompt): relative RMSE 6.5–10.8 %, but the TP4 baseline's *own* warm-vs-cold (prefix-cache hit vs miss) difference is 3.0–10.1 %, so the bf16 split-vs-TP gap is within the baseline's self-noise; top-1 tokens 18/18 cold, 17/18 warm, identical to the baseline's self-agreement (`A/jamba-sg-validation.json`). 1+2 and 2+1 are impossible on Jamba-v0.1 (32 heads not divisible by 3); they were checked only on a random 12-head 4-layer Jamba fixture (RMSE 1.2–1.5e-7).
4. **Role rotation (`sg_rotate_roles`, Dec 1): parity validated on random fixtures only, fp32.** Fixed vs rotated agree to 2–3e-7 in the Mamba fixtures and 2.3e-5 in the Jamba fixture (CUDA graphs), except the 1+2 Mamba fixture with prefix caching on, where they differ by 8.9e-4 on the long prompt; no accuracy check of rotation on a real checkpoint exists. Capacity on real checkpoints (fp32, TP4 2+2, 256 MiB KV per rank): rotation raises Mamba-2.8B no-preemption concurrency from 20 to 42 (scheduler blocks 21 → 43) because the state is spread over 4 ranks instead of 2; Jamba is unchanged at 25 (204 blocks) (`A/sg-rotation-validation.json`).
5. **Unexplained discrepancy.** In the same file, with prefix caching ON the TP baseline differs from both split layouts by RMSE 5.4e-4 to 8.9e-4 on the 118-token fixture prompt (fp32), versus 3.4e-7 with prefix caching OFF; fixed and rotated still agree to 2–3e-7 with each other in all but the 1+2 case (8.9e-4). That is above the 1e-4 threshold the committed e2e test asserts, and the committed test runs with prefix caching off. The file also records that two runs of plain TP3 differed by 1.26e-4 when the scheduler chunked the long prompt differently.
6. **Expert parallelism (Dec 6): a null result.** Enabling `enable_expert_parallel` (EP size 4, 4 local experts per rank, 16 MoE layers) on Jamba fp32 2+2 changes neither cache blocks (204) nor no-preemption concurrency (25), for fixed or rotated layouts; probe times 24.7–25.0 s vs 24.2–26.0 s are within noise (`A/jamba-expert-parallel-capacity.json`).
7. **Harness (`B`).** `run.py` builds `LLM(Jamba-v0.1, bf16, tensor_parallel_size=4, mp, enforce_eager or cudagraph sizes [1,2,4], prefix caching on, chunked prefill 512, max_num_seqs 4, logprobs_mode="raw_logits", logits_processors=["fixed_continuation:FixedContinuation"], worker_extension_cls=jamba_cache_inspector.CacheInspector, +{enable_sg_parallel, gate 2, ssm 2} with --split)`, runs a cold and a warm pass over three prompts (5, 6, 2208 tokens) with forced 6-token continuations, asserts the per-rank cache layout, and saves `[18, 65536]` fp32 logits. `compare.py` computes RMSE, relative RMSE, max |Δ|, top-1 matches against the matching `tp4-eager`/`tp4-graphs` dump; it has no tolerance and no pass/fail, it only writes `/mnt/data/jamba-sg-validation.json`. All four logs end with "Saved logits" and a clean shutdown (weights 7 s, engine init 4 s eager / 21 s graphs, generation ~3 s). The `fixed_continuation` module is not in the copy and not in the git branch.
8. **`jamba_moe_compat`** is a `vllm.general_plugins` entry point (`entry_points.txt`) whose `register()` wraps `_custom_ops.topk_softmax` to pass an extra `None` for the `is_padding` argument when the compiled `_moe_C.topk_softmax` has the 7-argument schema (the Python source at `3034c8d` calls it with 6). It is the plugin form of the Aug-27 source shim NOTES.md records for commit `4c0c73684`. The 372 MB `moe-original.abi3.so` listed next to it is presumably the backed-up original `_moe_C` extension (inference; not copied).
9. **AIPerf run (`C/…192313Z`).** `aiperf profile --model ai21labs/Jamba-v0.1 --url http://127.0.0.1:8000 --endpoint-type completions --streaming --public-dataset speed_bench_throughput_1k --concurrency 4 --osl 512 --extra-inputs temperature:0` (AIPerf 0.14.0): 1536 requests, 0 errors, 0 cancelled, 3 early-EOS; ISL 976–1897 (mean 1208), OSL 512 for 1523 requests; duration 340,831 s = 3.94 days (2026-12-06 19:23:49 → 2026-12-10 18:04:21 UTC); output 2.30 tok/s, input 5.44 tok/s; TTFT avg 9,179 ms (p50 9,236, p99 12,232, max 17,045); ITL avg 1,719 ms (p50 1,718, p99 1,769, std 17 ms); request latency avg 886,459 ms (p99 913,260). Server `/metrics`: 197,376 engine steps (≈1.73 s per step; median ≈ 4 tokens per step, mean 13.4), 0 preemptions, queue time ≈0, KV usage 1.4 %, `enable_prefix_caching False`, `gpu_memory_utilization 0.92`, `mamba_cache_mode none`, block_size 160, mamba_block_size 4096, max_model_len 4096 (derived). Nothing in the artifacts records TP size, SG flags, dtype or GPU; GPU telemetry is empty (DCGM unreachable).
10. **Why 2.3 tok/s.** Not a client or protocol problem: no errors, retries, HTTP 4xx (0), queueing or preemption; every request simply took 512 × ~1.72 s + TTFT. The server decoded a 4-sequence batch at ~1.7 s per step for four days with 17 ms jitter. That speed is consistent (inference) with the FP32 + `cpu_offload 16 GiB per rank` Jamba configuration he used for the fp32 capacity runs the same afternoon (`jamba-expert-parallel-capacity.json`, 11:55 EST; its 25-request × 8-step probes took 24–26 s), not with a bf16 TP4 server on 4×A6000. As evidence on split-vs-TP performance the run is unusable: its server configuration is unlabeled and only one configuration was measured.
11. **Launch scripts.** `C/jamba-sg-tp-speedbench/experiment.sh` (Dec 6): one pass over `speed_bench_throughput_1k`, concurrency 4, OSL 512, completions endpoint (comment: the Jamba server has no chat template), AIPerf pinned `>=0.14,<0.15`. `C/jamba-sg-tp/experiment.sh` (Dec 11, newer): `--public-dataset spec_bench`, `--request-count 960` ("two passes over 480 prompts"), `--concurrency 1,2,4,8,16,32,64,128,256,512` sweep, OSL 512, `min_tokens:1`, `--ui simple`. No artifacts exist for the spec_bench script in the copy.
12. **Prototype patches (`C/masarani-uncommitted/`).** All four touch only the old PyTorch prototypes (`mamba-dtype`, `quantize`, `models/mamba_tp` HP benchmark, `model/send_recv`, `model/falcon_gate_modeling.py`): debug prints, timing instrumentation, a single-GPU "ORIGINAL" reference server, a profiler-based all-reduce latency capture, and an fp16-communication fix (reduce a temp tensor and copy back) that corrects the discarded-reduce bug NOTES.md F6 flagged. Latest embedded date is a CSV row stamped 2025-10-27. Nothing touches vLLM or postdates the Nov–Dec vLLM work (inference from content).
13. **Bring-up history (`A/mamba-logits-BBiTFG/`, Nov 21–22).** Python-API vs server logits for stock TP2 exact (RMSE 0); the first split 1+1 produced garbage (RMSE 26.4, argmax 444 " E" vs 12911 " Berlin"); after the exchange was introduced, 1+1 / 1+2 / 2+2 matched TP (bf16 RMSE 0.153 / 0.067 / 0.147, argmax equal, "hidden_equal" true in prefill, decode and mixed phases); stock TP2 re-checked exact after each change; a degenerate gate-only (ssm 0) run gave garbage (RMSE 21.5).
14. **Test suite counts.** `A/mamba-sg-validation.json`: 74 tests passed on Nov 29 in `tests/v1/e2e/general/test_mamba_sg_parallel.py` + `tests/v1/core/test_kv_cache_utils.py`; `A/sg-rotation-validation.json`: 79 passed on Nov 30 with the fixture RMSE assertion 1e-4. The branch adds `test_get_kv_cache_configs_with_cacheless_mamba_gate` (×4 params) and `test_scheduler_cache_includes_hybrid_mamba_state_from_ssm_worker` to the kv-cache tests.
15. **Gaps.** No Falcon-Mamba validation anywhere in vLLM; no accuracy validation of rotation on real checkpoints and none in bf16; no split-vs-TP performance comparison (the one AIPerf run is a single unlabeled configuration, and the design doc's Nov-1 microbenchmark gate is for a different, never-built design); every accuracy run used `max_num_seqs ≤ 4`, so continuous-arrival batch reordering (the Aug-era corruption class) is covered only by the e2e test's mixed prefill/decode step and the Nov-22 "phases" check; the prefix-caching discrepancy in item 5 is unexplained.

---

## 1. The six JSON result files (`A`)

### 1.1 `mamba-sg-validation.json` — 2026-11-29 15:02 EST, 5.8 KB

Schema: `model`, `hardware`, `method`, `relative_rmse` (definition), `prompt_token_ids` (3 prompts: 12, 7, 241 tokens; prompt 1 is "The capital of France is Paris. The capital of Germany is"), `comparisons[]` (each: `dtype`, `gate_ranks`, `ssm_ranks`, `reference_tensor_parallel_size`, `reference_execution`, `split_execution`, `logit_shape`, `logits_rmse`, `relative_logits_rmse`, `max_absolute_logit_error`, `generated_tokens_matched`, `generated_tokens_total`), `pytest` (`passed`, `files`), `asymmetric_split_smoke_test`.

Configuration: `state-spaces/mamba-2.8b-hf`, NVIDIA RTX A6000, "three prompts with greedy decoding and chunked prefill; raw full-vocabulary logits from inference steps after warmup"; logits `[19, 50280]`, 18 generated tokens. Metric: RMSE of raw logits vs the stock TP run of the same world size, relative RMSE = RMSE / RMS(reference), max |Δ|, greedy tokens matched. Baseline is always eager TP.

| dtype | split | reference | split exec | RMSE | rel. RMSE | max abs | tokens |
|---|---|---|---|---|---|---|---|
| FP32 | gate 1 + ssm 1 | TP2 eager | eager | 4.16e-6 | 1.9e-7 | 2.7e-5 | 18/18 |
| BF16 | 1 + 1 | TP2 eager | eager | 0.0932 | 4.28e-3 | 0.5 | 17/18 |
| BF16 | 1 + 1 | TP2 eager | CUDA graphs | 0.0970 | 4.45e-3 | 0.5 | 17/18 |
| BF16 | 2 + 2 | TP4 eager | eager | 0.1324 | 6.07e-3 | 0.572 | 18/18 |

`pytest`: 74 passed in `tests/v1/e2e/general/test_mamba_sg_parallel.py` and `tests/v1/core/test_kv_cache_utils.py`.
`asymmetric_split_smoke_test`: randomly initialised 3-layer Mamba-1, BF16, gate 1 + ssm 2 vs TP3, logits `[19, 192]`, RMSE 0.0097 (relative 0.0092), 18/18 tokens — a smoke test of the 1+2 layout, which needs 3 ranks.

Reading: pass. fp32 is at the floating-point noise floor; bf16 max |Δ| of 0.5 is two bf16 ULPs at logit magnitude 32–64 (inference), and the one token flip out of 18 in bf16 is the usual near-tie behaviour.

### 1.2 `mamba-asymmetric-split-rmse.json` — 2026-11-29 15:16 EST, 6.2 KB

Schema: `model`, `checkpoint_revision` (`96c48e0292b63f5346b6d30061af2551f7101e26`), `hardware`, `method`, `logit_shape` `[3, 6, 50280]`, `logits_per_comparison` 905,040, `comparisons[]` (`dtype`, `left`, `right`, `logits_rmse`, `rmse_relative_to_right`, `first_generation_position_rmse`, `cached_decode_rmse`, `max_absolute_logit_error`, `argmaxes_matched_at_fixed_histories`), `prompt_token_ids` (same 3 prompts), `fixed_continuation_token_ids` (6 per prompt; e.g. ` Berlin. The capital of Italy` ids 12911, 15, 380, 5347, 273, 9972).

"Asymmetric split" means unequal role sizes: `gate1-ssm2` (1 gate rank + 2 SSM ranks = TP3) and `gate2-ssm1` (TP3), compared with each other and with `tp1`. Method: eager, chunked prefill, three prompts, six fixed continuation positions per prompt; raw logits captured before sampling so every configuration sees the identical token history. `first_generation_position_rmse` isolates the position produced at the end of prefill; `cached_decode_rmse` covers the five positions decoded from the cached recurrent state.

| dtype | left | right | RMSE | rel. | prefill-end RMSE | cached-decode RMSE | max abs | argmax |
|---|---|---|---|---|---|---|---|---|
| bf16 | gate1-ssm2 | gate2-ssm1 | 0.1067 | 4.87e-3 | 0.1086 | 0.1063 | 0.5 | 18/18 |
| bf16 | gate1-ssm2 | tp1 | 0.1114 | 5.08e-3 | 0.0747 | 0.1173 | 0.625 | 17/18 |
| bf16 | gate2-ssm1 | tp1 | 0.1036 | 4.73e-3 | 0.0940 | 0.1054 | 0.5 | 17/18 |
| fp32 | gate1-ssm2 | gate2-ssm1 | 4.56e-6 | 2.1e-7 | 5.25e-6 | 4.41e-6 | 3.2e-5 | 18/18 |
| fp32 | gate1-ssm2 | tp1 | 6.35e-6 | 2.9e-7 | 6.08e-6 | 6.40e-6 | 4.4e-5 | 18/18 |
| fp32 | gate2-ssm1 | tp1 | 6.25e-6 | 2.8e-7 | 5.73e-6 | 6.35e-6 | 5.0e-5 | 18/18 |

Reading: pass. Both asymmetric layouts are indistinguishable from TP1 in fp32 on the real 2.8B checkpoint, and the decode path (cached state) is as accurate as the prefill-end position.

### 1.3 `jamba-sg-validation.json` — 2026-11-29 15:44 EST, 4.5 KB (written by `B/compare.py`)

Schema: `model` (`ai21labs/Jamba-v0.1`), `checkpoint_revision` (`9efd11575ba791d9e3d25d4c8b670e78506b2df7`), `dtype` bfloat16, `hardware` "4 x NVIDIA RTX A6000", `method`, `prompt_lengths` `[5, 6, 2208]`, `fixed_continuation_token_ids` (6 per prompt), `reference_runs{tp4-eager, tp4-graphs}` each with `cached_tokens{cold, warm}` and `warm_vs_cold` metrics, `runs{split-eager, split-graphs}` each with `reference`, `cache_layout[]` (per rank `attention_layers`, `mamba_layers`), `cold`, `warm`, `warm_vs_cold` metric blocks (`logits_rmse`, `relative_rmse`, `max_absolute_error`, `top_tokens_matched`, `token_positions` 18, `vocabulary_size` 65536, `cached_tokens`).

Configuration: TP4, split = gate 2 + SSM 2; cache layout under the split: ranks 0–1 own 4 attention layers and 0 Mamba layers, ranks 2–3 own 4 attention + 28 Mamba layers (Jamba-v0.1 has 4 attention and 28 Mamba layers). Cold = first request (0 cached tokens); warm = second identical request with prefix caching on (2048 of the 2208 prompt tokens cached for prompt 3; the attention block size was forced to 2048 by the Mamba page alignment, see `B` logs). Metric: logits RMSE vs the same-execution TP4 run.

| run | vs | pass | RMSE | rel. RMSE | max abs | top-1 |
|---|---|---|---|---|---|---|
| tp4-eager | itself | warm vs cold | 0.4012 | 0.1008 | 6.16 | 17/18 |
| tp4-graphs | itself | warm vs cold | 0.1202 | 0.0302 | 1.375 | 17/18 |
| split-eager | tp4-eager | cold | 0.3261 | 0.0819 | 2.47 | 18/18 |
| split-eager | tp4-eager | warm | 0.4323 | 0.1084 | 6.47 | 17/18 |
| split-eager | itself | warm vs cold | 0.2893 | 0.0724 | 2.70 | 18/18 |
| split-graphs | tp4-graphs | cold | 0.2578 | 0.0648 | 3.66 | 18/18 |
| split-graphs | tp4-graphs | warm | 0.2687 | 0.0673 | 4.56 | 17/18 |
| split-graphs | itself | warm vs cold | 0.0985 | 0.0247 | 0.75 | 18/18 |

Reading: inconclusive on its own. The split-vs-TP relative RMSE (6.5–10.8 %) is the same size as the TP4 baseline's own prefix-cache-hit vs miss difference (3.0–10.1 %), so bf16 noise dominates; top-1 agreement is complete on cold passes and the one warm flip (17/18) is exactly the baseline's own warm-vs-cold flip. The fp32 file below settles it.

### 1.4 `fp32-mamba-jamba-tp-rmse.json` — 2026-11-29 16:17 EST, 11.3 KB

Schema: `dtype` float32, `execution` "eager with TF32 disabled", `method` "RMSE across all vocabulary logits at identical fixed-continuation positions", `hardware`, `models{mamba, jamba, jamba-fixture}` each with `checkpoint`, `rmse{tp1,tp2,tp4}{gate1-ssm1, gate1-ssm2, gate2-ssm1, gate2-ssm2}`, `logit_elements_per_comparison`, `prompt_token_ids`, `fixed_continuation_token_ids`, and for Jamba `unsupported_layouts` and `runtime{layout}{dtype, offload_gib_per_rank, parameter_counts[]}`.

Matrix: every split layout (world size = gate + ssm) against each stock TP size. RMSE values:

| model | vs | 1+1 | 1+2 | 2+1 | 2+2 |
|---|---|---|---|---|---|
| mamba-2.8b (905,040 logits) | tp1 | 6.56e-6 | 6.35e-6 | 6.84e-6 | 6.59e-6 |
| | tp2 | 4.19e-6 | 5.92e-6 | 5.95e-6 | 5.19e-6 |
| | tp4 | 6.30e-6 | 5.42e-6 | 5.41e-6 | 3.87e-6 |
| Jamba-v0.1 (589,824 logits; prompts 5/6/12 tokens, 3 continuations each) | tp1 | 8.01e-6 | n/a | n/a | 7.51e-6 |
| | tp2 | 6.42e-6 | n/a | n/a | 5.81e-6 |
| | tp4 | 6.63e-6 | n/a | n/a | 5.83e-6 |
| random 4-layer Jamba, 12 heads (3,456 logits) | tp1 | 1.44e-7 | 1.53e-7 | 1.49e-7 | 1.52e-7 |
| | tp2 | 1.25e-7 | 1.44e-7 | 1.48e-7 | 1.40e-7 |
| | tp4 | 1.40e-7 | 1.30e-7 | 1.37e-7 | 1.23e-7 |

`unsupported_layouts` for Jamba-v0.1: "Jamba-v0.1 has 32 attention heads, which do not divide across three TP ranks" (1+2, 2+1). `runtime` (Jamba fp32): tp1 51.57 B parameters on one rank with 168 GiB CPU offload; tp2 25.79 B per rank, 68 GiB offload; tp4 12.89 B per rank, 16 GiB offload; gate1-ssm1 26.19 B / 26.32 B per rank (+1.6 % / +2.1 % vs tp2), 68 GiB; gate2-ssm2 13.10 B ×2 / 13.16 B ×2 (+1.6 % / +2.1 % vs tp4), 16 GiB. The fixture ran without offload.

Reading: pass. All real-checkpoint comparisons are 3.9e-6 to 8.0e-6, the same as TP-vs-TP differences, for both models. The parameter counts quantify the split's replication overhead: +1.6 % (gate ranks) and +2.1 % (SSM ranks) of per-rank weights.

### 1.5 `sg-rotation-validation.json` — 2026-11-30 20:06 EST (= Dec 1 01:06 UTC), 30 KB

Schema: `gpu`, `precision` float32, `checkpoints_for_capacity{mamba, jamba}` (repo + revision), `capacity{mamba, jamba}{fixed, rotated}`, `capacity_method`, `fixture_accuracy{mamba-2+2-graph, jamba-2+2-graph, mamba-1+2-eager, mamba-1+2-eager-no-prefix, mamba-2+1-eager}`, `fixture_accuracy_method`, `initial_scheduling_diagnostic`, `repository_tests`.

"Rotation" = `ParallelConfig.sg_rotate_roles`, documented in the branch as "Shift the gate ranks by one tensor-parallel rank per Mamba mixer" (`vllm/config/parallel.py:126`); `MambaSGExchange.for_mixer` passes `rotation=mixer_index` (`mamba_sg.py:35`) and a rank is a gate rank iff `(rank - rotation) % tp < gate_size` (`mamba_sg.py:44`). Consequence: each rank is an SSM rank in `tp - gate` out of every `tp` consecutive Mamba layers, so the recurrent state is spread over all ranks instead of living only on the SSM ranks. The committed CPU test checks exactly this (`ssm_counts == [tp_size - gate_size] * tp_size`, role string `GSSSSSSG` for the 8th layer at TP8/gate 2).

Capacity (`capacity_method`: eager, prefix caching off, chunked prefill, TP4, gate 2 + ssm 2, success = "all submitted requests running simultaneously, zero preemptions"; each probe: 128-token prompts, 8 decode tokens, 256 MiB KV budget per rank, `max_num_batched_tokens` 4096, `max_num_seqs` 256):

| model | layout | per-rank state | scheduler blocks | max no-preemption concurrency | probe times |
|---|---|---|---|---|---|
| mamba-2.8b | fixed | ranks 0,1: 0 SSM layers, 0 B; ranks 2,3: 64 layers, 261.5 MB | 21 | 20 | 20 req 2.5 s; 21 req 2.2 s (peak 20) |
| mamba-2.8b | rotated | every rank 32 layers, 267.7 MB | 43 | 42 | 42 req 5.0 s; 43 req 3.3 s (peak 42) |
| Jamba-v0.1 (16 GiB offload/rank) | fixed | ranks 0,1: 4 attn + 0 SSM; ranks 2,3: 4 attn + 28 SSM; 267.4 MB each | 204 | 25 | 25 req 26.0 s; 26 req 39.8 s |
| Jamba-v0.1 | rotated | every rank 4 attn + 14 SSM; 267.4 MB | 204 | 25 | 25 req 24.2 s; 26 req 36.1 s |

Fixture accuracy (`fixture_accuracy_method`: FP32 weights, raw full-vocabulary logits `[8, 384]` = 2 prompts (3 and 118 tokens) × 4 continuation tokens, TF32 disabled for PyTorch and Triton, "submit all prompts before stepping the engine so layouts use identical chunks"). Comparisons tp/fixed/rotated × cold/warm; `cache_hits` warm `[0, 96]` where prefix caching is on; `cuda_graph_modes` for the graph configs: cold `{NONE: 2, FULL: 3}`, warm `{NONE: 1, FULL: 3}`.

| fixture | prefix caching | tp vs fixed (cold) | tp vs rotated (cold) | fixed vs rotated (cold) | rotated cold vs warm |
|---|---|---|---|---|---|
| mamba-2+2-graph (TP4) | on | 5.39e-4 | 5.39e-4 | 2.27e-7 | 2.11e-7 |
| jamba-2+2-graph (TP4) | on | 7.60e-6 | 2.26e-5 | 2.34e-5 | 1.11e-7 |
| mamba-1+2-eager (TP3) | on | 6.80e-4 | 8.04e-4 | 8.93e-4 | 2.35e-7 |
| mamba-1+2-eager-no-prefix (TP3) | off | 3.43e-7 | 3.35e-7 | 3.06e-7 | 0.0 |
| mamba-2+1-eager (TP3) | on | 6.80e-4 | 6.80e-4 | 3.00e-7 | 2.47e-7 |

Per-step detail: in every prefix-caching-on Mamba fixture the first four steps (the 3-token prompt) agree to ~3e-7 and the last four steps (the 118-token prompt) show ~1e-3 (max |Δ| 2.9e-3 to 5.7e-3); with prefix caching off all eight steps are ~3e-7. For `mamba-1+2-eager` even fixed vs rotated differs by 8.9e-4 on the long prompt, whereas `mamba-2+1-eager` fixed vs rotated is 3.0e-7. The warm passes reproduce the cold passes to ~2e-7 everywhere, so each layout is self-consistent across the prefix-cache path.

`initial_scheduling_diagnostic`: "The multiprocess scheduler used different prefill chunks between runs. In two executions of the same native Mamba TP3 config, the longer prompt differed. Jamba worker traces also showed first batches of 64 versus 3 tokens. The parity table uses identical admission." Same-config TP3 rerun RMSE 1.26e-4 (max |Δ| 7.3e-4), all on the long prompt.

`repository_tests`: 79 passed in the two test files, `fixture_rmse_assertion` 1e-4.

Reading: pass for fixed-vs-rotated parity and for the capacity claim; inconclusive/open for TP-vs-split parity with prefix caching enabled (5e-4 to 9e-4 in fp32 is far above the 3e-7 floor and above the test's 1e-4 assertion; the file offers no explanation).

### 1.6 `jamba-expert-parallel-capacity.json` — 2026-12-06 11:55 EST, 13.9 KB

Schema: `checkpoint`, `revision`, `hardware`, `dtype` float32, `tensor_parallel_size` 4, `gate_size` 2, `ssm_size` 2, `expert_parallel_size_when_enabled` 4, `kv_cache_budget_mib_per_gpu` 256, `cpu_offload_gib_per_rank` 16, `prompt_tokens` 128, `decode_steps` 8, `layouts{fixed, rotated}{expert_parallelism_off, expert_parallelism_on, cache_block_change, no_preemption_concurrency_change}`. With EP on, each rank's cache entry adds `expert_parallel_rank`, `expert_parallel_size` 4, `expert_tensor_parallel_size` 1, `local_expert_ids` (4 of 16 per rank), `moe_layers` 16, `expert_down_weight_shape` `[4, 4096, 14336]`, `cache_group_layers`.

"Expert-parallel capacity" = does enabling vLLM expert parallelism (experts sharded by rank instead of tensor-sliced) change the KV/state capacity or admission of the SG split? Result: the `expert_parallelism_off` blocks are byte-identical copies of the Nov-30 Jamba capacity entries (same probe times 26.02 / 39.83 s and 24.21 / 36.08 s); with EP on: fixed 204 blocks, 25 concurrency, probes 24.68 / 36.00 s; rotated 204 blocks, 25 concurrency, probes 24.98 / 36.66 s; `cache_block_change` 0 and `no_preemption_concurrency_change` 0 for both layouts. The `cache_group_layers` entries show the fixed layout's gate ranks own only the attention group (`[4, 0, 0, 0, 0, 0, 0, 0]`) while SSM ranks own all eight groups; under rotation every rank owns `[2, 2, 2, 2, 2, 2, 2, 4]`.

Reading: measurement with a null result; EP is orthogonal to the SG split's cache capacity.

### 1.7 Summary table

| file | date (EST) | model | configuration vs baseline | metric | result | reading |
|---|---|---|---|---|---|---|
| mamba-sg-validation.json | Nov 29 15:02 | mamba-2.8b-hf (A6000) | fp32 1+1 vs TP2 eager; bf16 1+1 eager and CUDA graphs vs TP2 eager; bf16 2+2 vs TP4 eager; bf16 random 3-layer 1+2 vs TP3 | raw-logit RMSE, relative RMSE, max abs, greedy tokens matched (18) | fp32 4.2e-6; bf16 0.093 / 0.097 / 0.132 (rel. 0.43–0.61 %), 17/17/18 of 18 | pass |
| mamba-asymmetric-split-rmse.json | Nov 29 15:16 | mamba-2.8b-hf | 1+2 vs 2+1 vs TP1, bf16 and fp32, eager | RMSE at 18 fixed-history positions, prefill-end vs cached-decode split, argmax matches | fp32 4.6–6.3e-6, 18/18; bf16 0.104–0.111 (rel. 0.5 %), 17–18/18 | pass |
| jamba-sg-validation.json | Nov 29 15:44 | Jamba-v0.1 (4×A6000) | bf16 2+2 vs TP4, eager and CUDA graphs, cold and warm (prefix cache) | RMSE, rel. RMSE, max abs, top-1 of 18 | split vs TP rel. 6.5–10.8 %; baseline's own warm-vs-cold 3.0–10.1 %; top-1 18/18 cold, 17/18 warm | inconclusive alone (bf16 noise floor); resolved by fp32 file |
| fp32-mamba-jamba-tp-rmse.json | Nov 29 16:17 | mamba-2.8b, Jamba-v0.1, random 12-head Jamba | all split layouts vs TP1/TP2/TP4, fp32 eager, TF32 off | RMSE over all logits at fixed positions | mamba 3.9–6.8e-6; Jamba 5.8–8.0e-6 (1+1, 2+2 only); fixture 1.2–1.5e-7 (all four) | pass |
| sg-rotation-validation.json | Nov 30 20:06 | random fixtures (accuracy); mamba-2.8b + Jamba-v0.1 (capacity) | fixed vs rotated vs TP, fp32, graphs/eager, prefix caching on/off; capacity at 256 MiB/rank | RMSE per step; scheduler blocks and max no-preemption concurrency | fixed≈rotated 2–3e-7 (Jamba graphs 2.3e-5); TP vs split 3e-7 without prefix caching, 5–9e-4 with; Mamba concurrency 20→42, Jamba 25→25; 79 tests pass | pass (parity, capacity); open (prefix-caching gap) |
| jamba-expert-parallel-capacity.json | Dec 6 11:55 | Jamba-v0.1 fp32, TP4 2+2, 16 GiB offload/rank | EP off vs EP=4, fixed and rotated | blocks, no-preemption concurrency, probe seconds | 204/25 in all four cells; Δ = 0; times 24.2–26.0 s vs 24.7–25.0 s | null result |

### 1.8 `A/mamba-logits-BBiTFG/` (Nov 21–22) — the bring-up trail

Not one of the six, but it is the earliest evidence. Ten `.pt` files of ~102 KB (each a single `[1, 50280]` bf16 logit row, i.e. the next-token logits of the 12-token prompt "The capital of France is Paris. The capital of Germany is"), the matching OpenAI-completions responses (`system_fingerprint` `vllm-0.1.dev18776+g3034c8d38-tp{2,3,4}-…`, so vLLM at upstream `3034c8d`), `offline_request.json` (seed 42, expected token 12911 " Berlin") and comparison JSONs:

| time (EST) | file | configuration | RMSE | max abs | argmax |
|---|---|---|---|---|---|
| Nov 21 21:18 | comparison.json | Python API vs HTTP server, stock TP2, bf16, eager | 0.0 (exact) | 0 | 12911 = 12911 |
| Nov 21 21:21 | split_vs_unsplit_comparison.json | first split, gate 1 + ssm 1 (TP2) vs stock TP2 | 26.36 | 60.75 | 444 (" E") ≠ 12911 |
| Nov 21 21:37 | unsplit_after_gate_sharding_comparison.json | stock TP2 after the gate-sharding change, regression check | 0.0 | 0 | equal |
| Nov 22 01:41 | split_exchange_vs_unsplit_comparison.json | split 1+1 with the exchange vs stock TP2 | 0.1527 | 0.5 | equal |
| Nov 22 02:13 | branch_tp_2_2_comparison.json | gate 2 + ssm 2 (world 4) vs unsplit | 0.1469 | 0.5 | equal; phases prefill/decode/mixed `hidden_equal` true |
| Nov 22 02:14 | branch_tp_1_2_comparison.json | gate 1 + ssm 2 (world 3) | 0.0674 | 0.25 | equal; phases true |
| Nov 22 02:14 | branch_tp_1_1_comparison.json | gate 1 + ssm 1 (world 2) | 0.1527 | 0.5 | equal; phases true |
| Nov 22 02:15 | gate_only_vs_unsplit_comparison.json | tensor_parallel_size 1, gate 1, ssm 0 (degenerate) | 21.46 | 60.75 | 444 ≠ 12911 |
| Nov 22 02:15 | unsplit_after_branch_tp_comparison.json | stock TP2 regression check | 0.0 | 0 | equal |

The `phases` block (prefill 12 tokens / decode 1 / mixed 12+1 with `hidden_equal: true`) indicates a hidden-state equality check across ranks or against the unsplit run in each scheduling phase (inference; the script that produced it was not copied). The branch `hazem/ssm-gate-split` (commit `5ff671d`, Nov 22 07:26 UTC, "Support independent tensor parallelism for Mamba gate and SSM") is the code state these runs correspond to; it carried different tests (`tests/config/test_mamba_sg_tp.py`, `tests/distributed/test_mamba_sg_tp_rank.py`) that the Nov-30 branch replaced.

## 2. The Jamba harness (`B`) and its four logs

### 2.1 `run.py` (4.6 KB, Nov 29 15:39)

- Arguments: `label`, `--split`, `--graphs`, `--model` (default `/tmp/huggingface/hub/models--ai21labs--Jamba-v0.1/snapshots/9efd1157…`).
- Prompts (tokenised with the Jamba tokenizer, no special tokens): "The capital of Germany is" (5), "In the morning, the river" (6), a 220× repeated sentence + "The main idea of this passage is" (2208). Continuations: the first 6 tokens of " Berlin. It is the largest city", " was still and the sky was clear", " that language is a rich system".
- Engine: `LLM(model, dtype="bfloat16", tensor_parallel_size=4, distributed_executor_backend="mp", worker_extension_cls="jamba_cache_inspector.CacheInspector", enforce_eager=not --graphs, compilation_config={"cudagraph_capture_sizes": [1, 2, 4]} if --graphs, gpu_memory_utilization=0.84, max_model_len=4096, max_num_batched_tokens=512, max_num_seqs=4, async_scheduling=False, enable_prefix_caching=True, enable_chunked_prefill=True, skip_tokenizer_init=True, logprobs_mode="raw_logits", max_logprobs=-1, logits_processors=["fixed_continuation:FixedContinuation"], **{enable_sg_parallel: True, tensor_parallel_gate_size: 2, tensor_parallel_ssm_size: 2} if --split)`.
- After construction it calls `llm.collective_rpc("jamba_cache_layout")` and asserts every rank reports 4 attention layers and `mamba_layers == (0 if split and rank < 2 else 28)`.
- Sampling: `temperature=0`, `max_tokens=len(continuation)`, `logprobs=-1` (full vocabulary), `flat_logprobs=True`, `ignore_eos=True`, `detokenize=False`, `extra_args={"continuation": tokens}` (consumed by the `FixedContinuation` logits processor, which forces the generated token so all configurations evaluate logits on identical histories — inference from the name and the `extra_args`; the module itself is not in the copy and `git grep FixedContinuation hazem/switch-ssm-gate` finds nothing).
- Two passes, "cold" then "warm"; for each request it asserts the emitted tokens equal the continuation, rebuilds a dense `[65536]` fp32 row from the flat logprobs for each position, asserts finiteness, records `num_cached_tokens`, and asserts the warm pass cached tokens for the long prompt. Saves `{passes: {cold, warm: {logits [18, 65536], cache_hits}}, prompts, continuations, cache_layout}` to `<label>.pt` (the 9.4 MB dumps in the listing).

### 2.2 `compare.py` (2.9 KB, Nov 29 15:39)

Loads `tp4-eager.pt`, then for each layout name given on the command line picks the reference `tp4-graphs` if "graphs" is in the name else `tp4-eager`, asserts identical prompts/continuations and shape `(18, 65536)`, and computes in float64: `logits_rmse`, `relative_rmse` (= RMSE / RMS of the reference), `max_absolute_error`, `top_tokens_matched` (argmax equality count), `token_positions`, `vocabulary_size`, for cold, warm, and the run's own warm-vs-cold, plus each reference's warm-vs-cold. No threshold, no exit status: it writes `/mnt/data/jamba-sg-validation.json` and prints it. The `__pycache__/compare.cpython-312.pyc` in the listing shows it was imported/run; the JSON's mtime (15:44:09) is four seconds after the last log (`tp4-eager.log`, 15:44:05).

### 2.3 `jamba_moe_compat.py` + `jamba_moe_compat-0.0.dist-info/entry_points.txt`

`entry_points.txt` declares `[vllm.general_plugins] jamba_moe_compat = jamba_moe_compat:register`; the hand-made dist-info makes `importlib.metadata` discover the plugin when the directory is on `sys.path` (running from `/tmp/jamba-sg-validation`). `register()` imports `vllm._custom_ops`, inspects `torch.ops._moe_C.topk_softmax.default._schema`; if the last argument is named `is_padding` it replaces `ops.topk_softmax` with a wrapper that forwards `(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize, e_score_correction_bias, None)`. Purpose: the compiled MoE extension in the container has a 7-argument `topk_softmax` while the Python at `3034c8d` calls the 6-argument form; without the shim Jamba's MoE routing would raise a schema error. NOTES.md §3.2 records the same fix done in Aug by editing `_custom_ops` (commit `4c0c73684`); the plugin achieves it without touching vLLM source. `moe-original.abi3.so` (371,958,128 bytes, listed, not copied) is presumably the original `_moe_C.abi3.so` saved before swapping/rebuilding the extension (inference). The `.pyc` for `jamba_moe_compat` confirms the plugin loaded.

### 2.4 `jamba_cache_inspector.py`

A `worker_extension_cls`: class `CacheInspector` with one RPC `jamba_cache_layout()` that counts `AttentionSpec` and `MambaSpec` entries in `self.get_kv_cache_spec()`. It is how the harness proves, per rank, that gate ranks own no Mamba state and SSM ranks own all 28 Mamba layers (the "Cache layout" lines in the logs).

### 2.5 The four logs

All four: vLLM `v0.1.dev18776+g3034c8d38`, `JambaForCausalLM`, world size 4 (mp, nccl 2.28.9, `PYNCCL` all-reduce because "Custom allreduce is disabled … more than two PCIe-only GPUs", SymmMem unsupported on capability 8.6 → RTX A6000), FlashAttention 2, Triton MoE backend with a "default MoE config … E=16,N=3584,device_name=NVIDIA_RTX_A6000" warning, "triton Mamba SSU backend", checkpoint 96.06 GiB read from an overlay filesystem, container IP 172.17.0.2. Warnings common to all: "Mamba cache mode is set to 'all' … when prefix caching is enabled" (experimental), "Setting attention block size to 2048 tokens to ensure that attention page size is >= mamba page size", a benign `deep_gemm` import failure (undefined symbol), Triton JIT compilations during inference, "Using None for EOS token id because tokenizer is not initialized". No errors, no tracebacks that affect the run.

| log | start–end (UTC) | config (`non-default args`) | load | init | Mamba page padding | KV cache | cache layout | result |
|---|---|---|---|---|---|---|---|---|
| split-graphs.log | 20:40:26–20:41:24 | TP4, `enable_sg_parallel`, gate 2, ssm 2, graphs (compile 9.5 s, capture 2 s) | 6.8 s; 24.39 / 24.52 GiB per rank | 21.2 s | 1247 % | 12.61 GiB, 407,296 tokens | ranks 0,1: 4 attn / 0 mamba; ranks 2,3: 4 / 28 | cold `[0,0,0]`, warm `[0,0,2048]`; saved; shutdown needed SIGTERM after grace period (leaked semaphores warning) |
| tp4-graphs.log | 20:41:33–20:42:31 | TP4 stock, graphs (compile 9.6 s) | 7.2 s; 24.02 GiB | 20.8 s | 2595 % | 13.09 GiB, 428,800 tokens | all ranks 4 / 28 | saved; same forced-kill shutdown warnings |
| split-eager.log | 20:42:40–20:43:19 | TP4 split 2+2, eager | 7.4 s; 24.39 / 24.52 GiB | 4.3 s | 1247 % | 12.81 GiB, 415,488 tokens | 0/0/28/28 | saved; clean exit |
| tp4-eager.log | 20:43:28–20:44:05 | TP4 stock, eager | 7.1 s; 24.02 GiB | 3.9 s | 2595 % | 13.33 GiB, 436,480 tokens | 28 everywhere | saved; clean exit |

Generation itself (both passes) took about 3 s per run. The split ranks hold 1.5–2.1 % more weight bytes than TP ranks (24.39/24.52 vs 24.02 GiB), matching the parameter counts in §1.4, and leave 4–5 % less KV memory. No comparison numbers appear in the logs; they were produced by `compare.py` afterwards (§1.3).

## 3. The AIPerf artifacts (`C/jamba-sg-tp-speedbench/artifacts/`)

`speed_bench_throughput_1k_20261206T192240Z/` is empty (created 2026-12-06 19:22:40 UTC, 33 s before the successful run; inference: a first launch that aborted before AIPerf wrote anything, retried at once). Everything below is `…192313Z/`.

Client (`profile_export_aiperf.json` → `run_info.cli_command`, `input_config`, `metadata`): AIPerf 0.14.0, benchmark id `134abc95ae66`, `aiperf profile --model 'ai21labs/Jamba-v0.1' --url 'http://127.0.0.1:8000' --endpoint-type 'completions' --streaming --public-dataset 'speed_bench_throughput_1k' --concurrency 4 --osl 512 --extra-inputs 'temperature:0' --output-artifact-dir '/home/hmasarani/jamba-sg-tp/artifacts/speed_bench_throughput_1k_20261206T192313Z'`. Dataset `nvidia/SPEED-Bench`, split `test`, subset `throughput_1k`: 1536 single-turn conversations (512 each of `high_entropy`, `mixed`, `low_entropy`), sequential sampling; `inputs.json` payloads are `{prompt (book-continuation prompts), model, stream: true, max_tokens: 512, temperature: 0, stream_options: {include_usage: true}}`. No `ignore_eos`, no `min_tokens`, no `--request-count` (one pass over the dataset). Note the artifact dir was `~/jamba-sg-tp/`; the copy lives under `jamba-sg-tp-speedbench/` (renamed later, inference).

Results (`profile_export_console.txt`, `profile_export_aiperf.csv/json`):
- Duration 340,831 s (2026-12-06 19:23:49 → 2026-12-10 18:04:21 UTC, 3.94 days); `is_complete` true, `was_cancelled` false; 1536 requests completed, error rate 0 %, 0 cancelled.
- ISL mean 1,208 (min 976, p50 1,202, p99 1,433, max 1,897); OSL mean 511.3 (512 for 1,523 requests; min 154); 3 OSL mismatches (154, 185, 182 tokens — "Server hit EOS token"), i.e. `finished_reason` length 1,533 / stop 3 on the server.
- Output token throughput 2.30 tok/s; input 5.44 tok/s; total 7.75 tok/s; request throughput 0.0045 req/s.
- TTFT avg 9,179 ms (min 3,817; p50 9,236; p90 11,489; p99 12,232; max 17,045). Time to second token avg 2,709 ms (p50 1,740, p75 3,791).
- ITL avg 1,719 ms (min 1,675; p50 1,718; p90 1,740; p99 1,769; max 1,786; std 17 ms); inter-chunk latency p50 1,707 ms, max 6,186 ms.
- Request latency avg 886,459 ms (min 277,062 for the 154-token output; p50 887,214; p99 913,260; max 920,220). Per-user output throughput 0.58 tok/s.
- Per-128-request buckets in start order: mean latency 879–894 s, mean TTFT 7.9–9.6 s, no drift over the four days (`profile_export.jsonl`, 1536 records, `was_cancelled` false everywhere, no error fields).
- GPU telemetry: none ("No GPU telemetry data collected"; DCGM at localhost:9400/9401 unreachable; the telemetry service was dropped after missed heartbeats).

Server (`server_metrics_export.json/csv`, scraped from `http://127.0.0.1:8000/metrics` every ~1.3 s, 295,615 fetches): `model_name ai21labs/Jamba-v0.1`, engine 0, Python 3.12.13. `vllm:cache_config_info` labels: `block_size 160`, `mamba_block_size 4096`, `mamba_cache_mode none`, `enable_prefix_caching False`, `gpu_memory_utilization 0.92`, `cache_dtype auto`, `num_gpu_blocks 4781`, `kv_cache_size_tokens 593,423`, `kv_cache_max_concurrency 144.88` (→ max_model_len 4096), `kv_offloading_backend native`. Counters/histograms over the run: `request_success` length 1,533 / stop 3 / abort 0 / error 0; `num_preemptions` 0; `num_requests_running` avg 3.97 (max 4), `num_requests_waiting` ≈ 0; `kv_cache_usage_perc` avg 1.4 %; `prompt_tokens` 1,856,958 (all `local_compute`, 0 prefix-cache hits); `generation_tokens` 785,420; `iteration_tokens_total` count 197,376 steps, avg 13.4 tokens/step (p50 ≈ 4) → 340,831 s / 197,376 = 1.73 s per engine step; `time_to_first_token_seconds` avg 9.18 s; `request_prefill_time_seconds` avg 6.55 s (p99 9.3 s); `request_decode_time_seconds` avg 877 s; `inter_token_latency_seconds` avg 1.719 s with 780,691 of 783,884 samples in the 1.0–2.5 s bucket; `request_queue_time_seconds` avg 1.5 ms; `e2e_request_latency_seconds` avg 886.5 s; HTTP `/v1/completions` POST 2xx 1,536, `/v1/chat/completions` 4xx 0, process RSS 1.2 GB, CPU 2,790 s. No metric exposes TP size, SG flags, dtype, or GPU model.

`logs/aiperf.log` (17.8 MB, 156,705 lines): 87 INFO, 1,480 WARNING, 24,801 ERROR lines — the errors are all the Textual dashboard's `LookupError(<ContextVar name='active_app'>)` hook failures (`on_profiling_progress`, `on_records_progress`, `on_worker_status_summary`), i.e. UI noise from a detached terminal, not request failures; the phase summary reads "Phase profiling complete | completed=1,536, cancelled=0, errors=0 | elapsed=340831.39s" and "Processed 1536 valid requests and 0 errors". Other warnings: GPU telemetry unreachable; "Token usage is reported but no prompt-cache read tokens were seen"; the three OSL-mismatch lines; a `profile_complete` relay timeout for the server-metrics manager at the end (results were still exported).

What happened to produce 2.3 tok/s: the client did nothing unusual (concurrency held at 4.0, no retries, 0 errors, 99.7 % connection reuse, HTTP sending 0.25 ms). The server produced one decode step for the 4 resident sequences every ~1.72 s, uniformly for four days, so each 512-token completion took ~877 s of decode plus ~9 s of prefill; the per-user rate was 0.58 tok/s and the aggregate 4 × 0.58 = 2.3 tok/s. A bf16 TP4 Jamba-v0.1 server on 4×A6000 decodes in tens of milliseconds per step (the Aug campaign's ITL at c=1 was 42–47 ms per NOTES.md F3); 1.7 s per step with 4 tokens matches a weight-streaming bound — consistent (inference) with the FP32 + 16 GiB-per-rank CPU-offload Jamba configuration he used for the fp32 capacity probes finished 2.5 h earlier the same day (`A/jamba-expert-parallel-capacity.json`: `dtype float32`, `cpu_offload_gib_per_rank 16`; 25 requests × 8 steps in 24–26 s). Which layout (TP4 stock, split 2+2, rotated) the server ran is not recorded anywhere in the artifacts.

## 4. The two `experiment.sh` scripts (`C`)

`jamba-sg-tp-speedbench/experiment.sh` (2026-12-06 14:17 EST, 2.6 KB): `set -euo pipefail`; `cd` to the script directory (AIPerf's resolved SPEED-Bench cache is relative to cwd); env-driven parameters with validation — `SERVER_URL` (default `http://127.0.0.1:8000`), `DATASET` (default `speed_bench_throughput_1k`, must match `^speed_bench_[a-z0-9_]+$`), `ENDPOINT_TYPE` (`completions` default; comment: "This Jamba server has no chat template; its /v1/completions endpoint works. Use ENDPOINT_TYPE=chat only after configuring a chat template"), `CONCURRENCY` (default 4, positive integer), `OUTPUT_TOKENS` (default 512), `HF_HOME` (under the script dir), `ARTIFACT_DIR` (default `artifacts/${DATASET}_$(date -u +%Y%m%dT%H%M%SZ)`); requires `aiperf` in `.venv/bin` or PATH (install hint `aiperf>=0.14,<0.15`); checks `/v1/models` reachability with curl; derives `MODEL` from `/v1/models` via `jq -er '.data[0].id'` unless `MODEL_ID` is set; runs `aiperf profile --model --url --endpoint-type --streaming --public-dataset --concurrency --osl --extra-inputs temperature:0 --output-artifact-dir "$@"`. This is exactly the CLI recorded in the Dec-6 run.

`jamba-sg-tp/experiment.sh` (2026-12-11 20:16 EST, 1.2 KB, five days later): same server/model discovery; prepends `.venv/bin` to PATH; results default to `artifacts/spec_bench_<UTC>`; default run length `--request-count 960` ("Two passes over 480 prompts") and `--ui simple`, both dropped if the caller passes any run-length or UI option; `aiperf profile --model --url --endpoint-type ${ENDPOINT_TYPE:-completions} --streaming --public-dataset spec_bench --concurrency ${CONCURRENCY:-1,2,4,8,16,32,64,128,256,512} --osl ${OUTPUT_TOKENS:-512} --extra-inputs temperature:0 min_tokens:1 --output-artifact-dir "$results" "$@"`.

Differences: dataset `spec_bench` vs `speed_bench_throughput_1k`; a concurrency sweep 1…512 in one invocation vs a single concurrency 4; two passes of 480 prompts (960 requests) vs one pass of 1536; `min_tokens:1` added; plain UI (the Dec-6 log's 24,801 dashboard errors are a plausible motive, inference); no input validation. What the datasets imply: SPEED-Bench `throughput_1k` is NVIDIA's serving-throughput set of ~1k-token prompts (measured ISL 976–1,897), a prefill-heavy long-prompt workload; `spec_bench` is the 480-prompt Spec-Bench suite (short, diverse prompts across six task categories, normally used for speculative-decoding evaluation), i.e. a decode-dominated workload — with OSL 512 and the 1…512 sweep it is the shape of a TP-vs-split comparison across load levels (inference). `C/jamba-sg-tp/` holds no `artifacts/` directory, so this script was never run or its results were not copied.

## 5. `C/masarani-uncommitted/*.patch`

All four files were written by the copy step on Dec 14 20:31; the only internal dates are CSV rows stamped 2025-10-27 and removed rows 2025-10-07/10. None touches vLLM.

| patch | file | gist |
|---|---|---|
| masarani_falcon-mamba-ssm-gate.patch (1.9 KB) | `model/falcon_gate_modeling.py` `FalconMambaMixer.__init__` | comments out `ssm_state_size`, `conv_kernel_size`, `conv1d`, `activation`, `use_falcon_mambapy`, `use_associative_scan` — strips SSM-only members from the gate-role Falcon mixer (gate rank keeps only `in_proj` + act). |
| masarani_mamba-sg-tp.patch (2.7 KB) | `model/send_recv/mamba_gate_modeling.py` `MambaMixer.forward` | drops an unused `in_proj_weights` and `set_seed(42)`; changes the gate rank's final projection from `out_proj(scan_output.T)` to `out_proj(gate.T)` — the gate rank now projects the raw gate, which is wrong unless its output is discarded; a timing or debugging edit (inference). |
| | `model/send_recv/mamba_ssm_modeling.py` `slow_forward` | adds `print(f"Layer forward: {layer_idx}")`. |
| | `run_3.py` | `-num_iter` default 10 → 1; stops regenerating/saving random `input_ids_3.pt` (uses the saved input). |
| masarani_mamba-ssm-gate.patch (8.0 KB) | `benchmark/benchmark_tp.py` | `n_gpus` 2 → 4; log `tp_latency.log` → `hp_latency.log`; one `server.infer(..., counter=N_ITER)` instead of a loop. |
| | `models/mamba_tp/mamba/mixer.py` | dumps per-layer `hidden_states` to `log/orig/hidden/hidden_{layer}.pt`; replaces CUDA-event timing and the per-block benchmark dicts with `dist.barrier()` + `perf_counter` wall-clock and a CSV-style line `HP, batch, seq, rank, counter, start, end`. |
| | `models/mamba_tp/mamba_server.py` | `MambaTPServer._infer` and `MambaHPServer._infer` (HP = two TP-2 replicas) loop `counter` iterations; HP's output copy-back commented out. |
| masarani.patch (34 KB) | `mamba-dtype/main.py` | dtype-experiment driver: port 23456; process group initialised with `rank=0, world_size=len(models)` for every process (a WIP bug); timing prints for model/input moves and forward; input becomes integer ids of shape `(2, 16, 2560)` passed as `inputs_embeds`; runs fp32 only, fp16 comparison commented out. |
| | `mamba-dtype/mconfig.py` | fixes imports (`transformers.*`, `import torch`), `residual_in_fp32` True → False. |
| | `mamba-dtype/mixer.py` | per-instance dtype from config; Python conv instead of `causal_conv1d_fn`; per-stage timing prints in `slow_forward`; A/B/ΔB cast to activation dtype instead of float32; debug prints per block. |
| | `quantize/benchmark.py` | inputs `(17,128)` → `(8,64)`; `METHODS` comment adds `ORIGINAL`; seed 42; `continue` after the sanity check (benchmark loop skipped). |
| | `quantize/mamba/mixer.py` | wraps both all-reduces (`x_proj` output and block output) in `torch.profiler` to record device time; fp16 communication now reduces a temporary and copies back (fixing the discarded-reduce bug NOTES.md F6 describes); pickles per-layer tensors + latency to `./data/output16|32/`. |
| | `quantize/mamba_results/*.csv` | old rows removed; two new rows 2025-10-27: TP 4 GPUs bs 8 seq 64 fp32/fp16-comm 30.65 s, DP 27.11 s. |
| | `quantize/mamba_server.py` | adds `MambaOriginalServer` (unparallelised single-GPU reference). |

Relevance: these are leftovers of the quantised-all-reduce study and the HP/send-recv prototypes described in NOTES.md §3.1/§5.3/§6 F5–F6. Nothing here is more recent than the vLLM work (the CSV rows are the latest embedded dates), and nothing feeds the vLLM split; the one item of lasting value is the corrected fp16 all-reduce + profiler measurement, which is what would be needed to redo the paper-era fp16 accuracy study properly.

## 6. Cross-reference: committed test vs manual validations

Committed test (`D`, 259 lines; added in `b84a237`, modified in `55ce7fb`):
1. `test_mamba_sg_rotation_keeps_shards_aligned[(8,2),(3,1),(3,2)]` — CPU only, monkeypatched `ParallelConfig`/TP group; builds `MambaSGExchange.for_mixer(parallel_config, 12, layer)` for every rank and layer, checks that the rolled channel ranges each rank sends to each peer match the peer's expectation, that same-role peers exchange nothing, that every rank is SSM in `tp - gate` of `tp` layers, and that the TP8/gate-2 role string in the last layer is `GSSSSSSG`.
2. `test_mamba_ssm_gate_logits_match_tensor_parallel` — 2 GPUs; random 2-layer Mamba-1 (vocab 128, hidden 96, intermediate 192, bias), fp32, `enforce_eager`, `enable_prefix_caching=False`, chunked prefill with `max_num_batched_tokens=32`, `max_num_seqs=2`, `max_model_len=64`, prompts `[1,23,41]` and `[1,37]*24`, 4 greedy tokens, full-vocab raw logits; TP2 stock vs fixed 1+1 vs rotated 1+1; asserts equal token ids and per-position logit RMSE < 1e-4 for all three pairs.
3. `test_jamba_ssm_gate_logits_match_tensor_parallel` — 4 GPUs; random 4-layer Jamba (vocab 256, hidden 128, 4 heads / 2 KV heads, attention at layers 1 and 3, 4 experts top-2 on every layer, `mamba_d_state` 8, dt_rank 8), fp32 eager, prefix caching off, same batching; a tuned fp32 MoE config written to `VLLM_TUNED_CONFIG_FOLDER` so the Triton MoE tile fits Ampere shared memory; TP4 vs fixed 2+2 vs rotated 2+2; for the rotated run asserts the per-rank SSM layer ownership `[[2], [], [0], [0, 2]]` (ranks 2,3 own Mamba layer 0; ranks 0,3 own layer 2 — roles shifted by one rank per mixer); RMSE < 1e-4.

| dimension | committed test | manual validations (A, B) |
|---|---|---|
| models | random 2-layer Mamba-1; random 4-layer Jamba | real `mamba-2.8b-hf` (rev 96c48e0); real `Jamba-v0.1` (rev 9efd115); random 3-layer Mamba-1 (bf16 1+2 smoke); random 12-head Jamba (fp32 all layouts); the rotation fixtures |
| layouts | 1+1 (TP2), 2+2 (TP4), rotated variants; CPU-only 3-rank and 8-rank role math | 1+1, 1+2, 2+1, 2+2 on real Mamba; 1+1, 2+2 on real Jamba (1+2/2+1 impossible: 32 heads); 1+2, 2+1, 2+2 rotation on fixtures |
| dtype | fp32 only | fp32 (decisive) and bf16 (real models) |
| execution | eager only | eager and CUDA graphs (bf16 1+1 Mamba; bf16 2+2 Jamba; fp32 fixtures 2+2 with graphs) |
| prefix caching | off | on for Jamba bf16 (cold/warm) and the rotation fixtures; off for the Mamba real-model runs and one fixture |
| batching | `max_num_seqs=2`, 32-token chunks, long prompt still prefilling when the short one decodes | `max_num_seqs=4`, 512-token chunks (Jamba); capacity probes up to 42 resident sequences but only preemption counts, not outputs |
| metric/threshold | RMSE < 1e-4 per position, token ids equal | RMSE/relative/max-abs/argmax reported, no threshold |
| rotation | parity on fixtures (fp32) | parity on fixtures (fp32) + capacity on real checkpoints; no real-checkpoint accuracy |
| performance | none | none usable (one unlabeled AIPerf configuration) |

Validated for Jamba vs Mamba: Mamba-2.8B has the fullest coverage (all four layouts, bf16 and fp32, eager and graphs, prefill-end vs cached decode). Jamba-v0.1 has fp32 1+1 and 2+2, bf16 2+2 with prefix caching under eager and graphs, cache-layout proofs per rank, capacity under rotation, and the EP null result; asymmetric layouts are covered only by a fixture. Rotation accuracy is fixture-only for both.

Missing: (a) Falcon-Mamba — no vLLM validation at all (the only Falcon material is the old prototype patch); (b) rotation accuracy on real checkpoints and in bf16; (c) any split-vs-TP throughput/latency measurement of the Dec implementation (the Nov-1 microbenchmark in `/tmp/pace-mmp/docs/sg_one_collective_design.md` §9 is for a different, never-built all-gather design and the Aug campaign is for the pair-send design); (d) the server configuration of the one AIPerf run; (e) continuous-arrival / preemption behaviour with outputs checked (every accuracy run used `max_num_seqs ≤ 4`); (f) an explanation of the prefix-caching-on TP-vs-split gap (5e-4 to 9e-4 fp32) and of the 1.26e-4 chunking sensitivity of plain TP3 — both above the test's 1e-4 threshold; (g) the `fixed_continuation` logits-processor module and the Nov-22 comparison scripts (not in the copies); (h) spec_bench results.

## Open questions

1. What server configuration (TP4 stock vs split 2+2 vs rotated; dtype; `cpu_offload_gb`) served the Dec 6–10 AIPerf run? Nothing in the artifacts says; the 1.7 s/step decode suggests fp32 + 16 GiB offload (inference). If so, the run measures PCIe weight streaming, not the parallel layout.
2. Why do TP and both split layouts differ by 5e-4 to 9e-4 (fp32) on the 118-token fixture prompt only when prefix caching is on, while agreeing to 3e-7 with it off and while fixed vs rotated agree to 3e-7? Is it the Mamba `cache mode 'all'` block-boundary state path, chunk alignment, or the split? The committed test cannot see it (prefix caching off).
3. Was the Jamba bf16 result ever rerun with a tighter noise floor (e.g. fp32 with prefix caching, or bf16 with more positions)? The bf16 file alone cannot distinguish split error from the baseline's own cache-path variance.
4. Where are `fixed_continuation.py`, the Nov-22 comparison scripts (producers of `branch_tp_*_comparison.json` with the `phases` check), and the scripts that wrote the fp32, asymmetric, rotation and EP JSONs? None is in the harness copy or the git branch.
5. Was `jamba-sg-tp/experiment.sh` (spec_bench sweep, Dec 11) ever run, and against which server?
6. Why is the first AIPerf artifact directory (`…192240Z`) empty — a failed start, or a cancelled run 33 s before the real one?
7. The vLLM commits carry Anurag Dutt's author/signoff and "Assisted-by: OpenAI Codex": was the container's git identity simply the user's, or were these committed on Hazem's behalf? (Affects provenance, not the evidence.)
8. Is `moe-original.abi3.so` the original `_moe_C` extension, and was the installed extension replaced or rebuilt (the 7-argument `topk_softmax` schema the plugin works around)?
9. Why do the prototype CSV rows carry 2025 dates when NOTES.md places the prototypes in 2026 — a wrong clock on the prototype box, or older work?
