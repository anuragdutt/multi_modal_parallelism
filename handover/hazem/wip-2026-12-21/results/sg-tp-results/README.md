# Mamba and Jamba split tensor parallelism in vLLM

Measurements from four NVIDIA RTX A6000 GPUs on 20 December 2026. The patch targets `/vllm` at `55ce7fbc3c8dcb1c94c0254c54af14d65f9ca611`. It leaves ordinary TP as the default.

## Small-batch inference

**The rotated FP32 split reduced decode latency at batches 1 and 2 on both models.** At batch 4, Mamba improved by 6% on four GPUs. Jamba was effectively tied with CUDA graphs. Its batch-4 request took 0.6% longer. All FP32 comparisons passed the 10⁻³ logit target and matched the greedy validation tokens. Full BF16 Jamba failed that accuracy check.

For Mamba, the largest gains came with two GPUs, where the split runs one collective per mixer. For Jamba on these four GPUs, use the optional BF16 expert storage with FP32 arithmetic to avoid CPU offload. Choose rotation to spread the recurrent cache evenly. Fixed and rotated Jamba had identical validation logits, and the decode-time difference between those two layouts was small.

The first three time columns give median milliseconds per decode step after the first token. Lower times are better. A ratio above 1 means the rotated split was faster. Request times include prefill. A dash marks missing measurements.

### Mamba 2.8B, FP32, four GPUs, decode CUDA graphs

| Batch | TP ms | Fixed ms | Rotated ms | TP / rotated | Request ms, TP → rotated |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.62 | 7.66 | 7.63 | 1.130× | 307.96 → 266.48 |
| 2 | 12.15 | 10.85 | 9.97 | 1.219× | 425.29 → 346.77 |
| 4 | 12.71 | 12.83 | 11.98 | 1.061× | 444.90 → 413.72 |

### Jamba v0.1, FP32, four GPUs, eager execution

| Batch | TP ms | Fixed ms | Rotated ms | TP / rotated | Request ms, TP → rotated |
|---:|---:|---:|---:|---:|---:|
| 1 | 41.21 | — | 39.27 | 1.049× | 714.38 → 696.66 |
| 2 | 67.40 | — | 65.01 | 1.037× | 1148.30 → 1121.22 |
| 4 | 90.23 | — | 89.43 | 1.009× | 1526.89 → 1524.41 |

### Jamba v0.1, FP32, four GPUs, decode CUDA graphs

| Batch | TP ms | Fixed ms | Rotated ms | TP / rotated | Request ms, TP → rotated |
|---:|---:|---:|---:|---:|---:|
| 1 | 39.76 | 38.48 | 38.01 | 1.046× | 691.67 → 677.79 |
| 2 | 66.14 | 64.33 | 64.16 | 1.031× | 1127.68 → 1107.80 |
| 4 | 88.82 | 88.57 | 88.65 | 1.002× | 1517.41 → 1525.93 |

Both GPU-resident Jamba tables use BF16 storage for the 768 expert tensors already in BF16 in this checkpoint. Each weight tile expands to FP32 before the matrix multiplication. Activations, routing, multiplication and accumulation use FP32. All layouts in each table use the same expert storage and MoE kernel settings. The loader verifies that the source expert weights have BF16 dtype. This option reduces parameter storage for Jamba TP from 48.03 to 27.03 GiB per GPU. The ordinary TP reference with expanded FP32 weights and the resident eager TP run produced exactly the same 1,048,576 logits.

### Mamba 2.8B, FP32, two GPUs, decode CUDA graphs

| Batch | TP ms | Fixed ms | Rotated ms | TP / rotated | Request ms, TP → rotated |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.35 | — | 9.50 | 1.301× | 423.66 → 337.84 |
| 2 | 16.92 | — | 12.62 | 1.340× | 578.05 → 444.15 |
| 4 | 17.93 | — | 14.28 | 1.255× | 612.60 → 498.97 |

## Numerical checks

Each main comparison uses four natural-language prompts with four greedy steps per prompt. The benchmark collects raw logits for every token in each vocabulary, including tokens outside the top predictions. Comparisons use identical prompt histories through the first differing prediction. Timings are measured in separate calls without logit collection. See the JSON files for prompts, token IDs, individual samples and worker layouts.

| Rotated split versus ordinary vLLM TP | Logits compared | RMSE | Largest absolute error | Same 16 tokens |
|---|---:|---:|---:|:---:|
| Mamba, four GPUs | 804,480 | 4.27e-06 | 2.29e-05 | yes |
| Mamba, two GPUs | 804,480 | 4.03e-06 | 2.1e-05 | yes |
| Jamba, resident FP32, eager | 1,048,576 | 7.62e-06 | 5.78e-05 | yes |
| Jamba, resident FP32, graphs | 1,048,576 | 8.19e-06 | 5.71e-05 | yes |
| Jamba, offloaded FP32 | 1,048,576 | 7.62e-06 | 5.78e-05 | yes |
| Jamba, full BF16 | 983,040 | 0.402 | 2.82 | no |

I ran the original Transformers Mamba TP model separately using `/root/mamba-tp/run_cache.py` and its sharding helper, model class, weights and saved input tensor. Both 128-token sequences produced the same four greedy tokens in the original model, vLLM TP and rotated vLLM. Across 402,240 logits, the rotated split had RMSE **1.78×10⁻⁵** and maximum absolute error **6.77×10⁻⁵** against that fresh Transformers run. Ordinary vLLM TP had RMSE 1.98×10⁻⁵. The script `check_mamba_reference.py` and `mamba-reference.json` document this comparison. The bundle includes these logits and the FP32 Jamba logits as PyTorch tensors. The file `cross-check.json` compares each Jamba layout to a separate expanded FP32 TP pass on the same validation prompts. Run `.venv/bin/python "$BUNDLE/compare.py" "$BUNDLE"` to check the saved Jamba tensors.

### Jamba configurations with limitations

**CPU offload.** At the same 10 GiB per GPU offload budget for both layouts, transfers dominated FP32 runtime. The split lost ground on batches 2 and 4. These short runs used three repetitions of five generated tokens.

| Batch | TP ms | Fixed ms | Rotated ms | TP / rotated | Request ms, TP → rotated |
|---:|---:|---:|---:|---:|---:|
| 1 | 1064.31 | — | 1053.45 | 1.010× | 5375.13 → 5341.35 |
| 2 | 1073.16 | — | 1090.00 | 0.985× | 6428.40 → 6529.34 |
| 4 | 1108.91 | — | 1115.19 | 0.994× | 6618.43 → 6664.52 |

**Full BF16.** GPU-resident BF16 computation changed two of 16 generated IDs on one prompt. Its RMSE of 0.402 fails the 10⁻³ threshold. Use the FP32 settings for this accuracy target. One validation prompt diverged on the third token, so its fourth row was excluded from the logit calculation. These figures are included to show the precision tradeoff.

| Batch | TP ms | Fixed ms | Rotated ms | TP / rotated | Request ms, TP → rotated |
|---:|---:|---:|---:|---:|---:|
| 1 | 36.61 | — | 30.83 | 1.187× | 587.96 → 495.41 |
| 2 | 39.66 | — | 31.06 | 1.277× | 669.82 → 527.03 |
| 4 | 40.36 | — | 32.56 | 1.239× | 683.39 → 551.40 |

## Implementation and rotation

- The Transformers reference in `/root/mamba-tp/model/modeling_mamba.py` reduces the SSM parameters and the residual block output across TP. The split in `/root/mamba-sg-tp/model/all_to_all_single` moves these sums into branch groups and exchanges the gate and scan values once.
- On equal splits, each rank has one partner with the same channel interval. One two-rank NCCL product reduction computes the gated scan on both partners. Equal branches reuse their communicators when swapping roles. Unequal splits exchange only overlapping channels in physical rank order, with no extra wraparound copies.
- A 1+1 split uses a single collective per Mamba mixer. A 2+2 split has one exchange between branches, an SSM-group sum for `x_proj` and an output sum in each branch. Mixed prefill and decoding can evaluate `x_proj` separately. Attention and feed-forward collectives in Jamba remain. Each branch owns an output projection so it can finish without another exchange across branches.
- Small split projections read each row once for up to four tokens. For FP32 computation the loader packs a projection into FP16 or BF16 only when every weight converts back exactly. Other FP32 matrices retain their original storage. The speedups include these kernels and storage changes. They cannot be attributed solely to the communication schedule.
- Rotation advances by the gate group size at each Mamba mixer, skipping attention. For any prefix of mixers, rank SSM counts differ by at most one. A hybrid cache planner merges groups only when each worker can fit the corresponding layers in the same pool.

### Four-GPU memory layout in FP32

| Layout | SSM layers on GPUs 0–3 | Parameter GiB on GPUs 0–3 | Cache groups | Cache blocks |
|---|---|---|---:|---:|
| Mamba TP | 64, 64, 64, 64 | 2.579, 2.579, 2.579, 2.579 | — | 86 |
| Mamba fixed | 0, 0, 64, 64 | 1.683, 1.683, 1.912, 1.912 | — | 43 |
| Mamba rotated | 32, 32, 32, 32 | 1.797, 1.797, 1.797, 1.797 | — | 86 |
| Jamba TP | 28, 28, 28, 28 | 27.032, 27.032, 27.032, 27.032 | 8 | 819 |
| Jamba fixed | 0, 0, 28, 28 | 26.036, 26.036, 26.278, 26.278 | 8 | 409 |
| Jamba rotated | 14, 14, 14, 14 | 26.157, 26.157, 26.157, 26.157 | 5 | 409 |

Parameter sizes exclude CUDA workspaces and caches. The cache budget is 512 MiB per GPU. Block sizes depend on the SSM shard width, so block counts alone do not measure usable context across TP and split layouts. Mamba rotation doubled the block count compared with fixed roles at the same split. Jamba retains attention on every rank and uses fewer cache groups when rotated.

### Reproducing the original slowdown

A separate run with synthetic prompts of 16 input IDs, 32 generated tokens and five repetitions reproduced the original Mamba regression. Median total request times in milliseconds are shown below. The files in `synthetic/` record this earlier diagnostic separately from the natural-language benchmarks.

| Batch | Ordinary TP | Previous rotated split | Updated rotated split |
|---:|---:|---:|---:|
| 1 | 307.84 | 366.17 | 269.72 |
| 2 | 425.10 | 528.41 | 350.05 |
| 4 | 445.51 | 571.45 | 417.85 |

## Environment and reproduction

- PyTorch 2.11.0+cu129, Triton 3.6.0, Transformers 5.14.1, vLLM source at the commit above with the installed precompiled extensions. The optional DeepGEMM binary could not load in this environment. The Jamba runs used Triton MoE and Triton attention.
- The machine failed the vLLM peer-access probes on all twelve directed GPU pairs. NCCL P2P was disabled for both layouts. A machine with working NVLink or PCIe peer access may have different results. TF32 was disabled. The included A6000 FP32 MoE tile configuration fits the shared-memory limit of these GPUs.
- Mamba uses the local `/root/mamba-tp/model/state_dict.pt` converted to Hugging Face format and paired with the tokenizer and configuration from `state-spaces/mamba-2.8b-hf`. Jamba uses the complete `ai21labs/Jamba-v0.1` checkpoint at revision `9efd11575ba791d9e3d25d4c8b670e78506b2df7`. No model weights are bundled.
- The benchmark starts fresh engines and warms each batch once. All main timed runs use a single engine at a time. It uses pretokenized prompts, greedy decoding, no prefix caching and synchronous scheduling. It reports medians of five requests with 32 generated tokens for Mamba or 16 for Jamba except for the offload test. Each decode value is the longest interval between first and last token in that batch divided by generated tokens minus one. Small differences close to 1× need confirmation on the target host. The results apply to short inputs and these checkpoints.

The working tree in this environment already contains the edits. Apply `vllm-sg.patch` only to a clean matching checkout. Run from `/vllm` with `BUNDLE` set to the extracted results directory.

```bash
export BUNDLE=/mnt/data/sg-tp-results
export MAMBA=/tmp/sg-perf/mamba
export JAMBA=/tmp/huggingface-cache/hub/models--ai21labs--Jamba-v0.1/snapshots/9efd11575ba791d9e3d25d4c8b670e78506b2df7
OFFLOAD_CHECK=1 REFERENCE_CHECK=1 bash "$BUNDLE/reproduce.sh"
```

To use the split in the vLLM CLI, supply the following options together. For a two-GPU split use 2, 1 and 1 for the three sizes.

```text
--dtype float32 --tensor-parallel-size 4 --enable-sg-parallel
--tensor-parallel-gate-size 2 --tensor-parallel-ssm-size 2 --sg-rotate-roles
```

To keep Jamba's original BF16 expert weights resident with FP32 computation, also supply the following options. This opt-in path supports unquantized CUDA inference with Triton, without expert parallelism or LoRA.

```text
--moe-backend triton --hf-overrides '{"jamba_bf16_expert_storage":true}'
```

`prepare_mamba.py` will create a fresh local conversion if needed. Pass `--metadata` pointing to the matching Hugging Face configuration and tokenizer directory and `--output` pointing to a new directory. To also test full BF16 Jamba, run the benchmark with `--model "$JAMBA" --enforce-eager --dtype bfloat16 --tokens 16 --repeats 5` using the environment in `reproduce.sh`. The benchmark exits with a nonzero status on greedy token divergence or logit RMSE above 10⁻³. The final script also checks the tokens from the last timed repetition. The archived raw-logit comparisons use the four-step validation calls. The two-GPU Mamba run also verified all 32 generated tokens per sequence against TP in the final timed repetition at every batch size. For the Jamba graph run, the timed sequences from the two split variants matched each other.

## Tests

All 87 targeted tests passed across the runs. The KV cache suite passed 75 cases, the new projection and normalization tests passed four, and the split parallelism suite passed six routing cases and two GPU model cases. The Mamba model test used two GPUs. The Jamba case covered mixed prefill and decoding, MoE, rotation and the extra expert storage option on four GPUs.

The first two-GPU initialization stalled when the driver reported peer access. Enabling vLLM's actual access probe resolved the problem. One Jamba fixture run stopped during profiling when a concurrent correctness check freed GPU memory. The isolated rerun passed. Ruff checks, formatting and whitespace checks passed. Applying the patch to the original source reproduced all 13 changed files byte for byte.

Use the peer-access and TF32 settings above for the tests on this host. The local HF cache below supplies the default configuration used by the cache fixtures.

```bash
export HF_HOME=/tmp/vllm-sg-review-hf HF_HUB_OFFLINE=1
export VLLM_SKIP_P2P_CHECK=0 NCCL_P2P_DISABLE=1 VLLM_USE_V2_MODEL_RUNNER=0
export NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee VLLM_WORKER_MULTIPROC_METHOD=spawn
.venv/bin/python -m pytest tests/v1/core/test_kv_cache_utils.py -q
.venv/bin/python -m pytest tests/kernels/mamba/test_mamba_ssm.py -k test_sg_ -q
.venv/bin/python -m pytest tests/v1/e2e/general/test_mamba_sg_parallel.py -q
```

`check_exchange.py` also checked Gloo against a dense product and biased projection with rotations and padding in 1+1, 2+2, 1+2, 2+1, 2+3 and 3+2 layouts. These extra unequal-split checks ran on CPU. The full-model GPU timings cover equal splits.
