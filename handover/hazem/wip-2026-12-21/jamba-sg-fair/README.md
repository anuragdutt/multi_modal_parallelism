# Jamba-v0.1 on four GPUs after removing fused RMSNorm

The updated SG path runs the three original RMSNorm modules for `dt`, `B`, and `C` separately. The paired product reduction, role rotation and cache changes are active. The optional `--sg-custom-projections` and BF16 expert storage override were both off in every measurement.

## Running your server

The workspace at `/vllm` already contains the changes. The cumulative `vllm-sg.patch` applies to the original checkout at `55ce7fbc3c8dcb1c94c0254c54af14d65f9ca611`. The smaller `remove-fused-jamba-rmsnorm.patch` targets the previous version distributed with the fused RMSNorm kernel and removes only that optimization and its test. These patches target different starting points. Use at most one on a separate checkout. Run one server at a time. The launcher uses port 8000 on all interfaces.

```bash
bash /mnt/data/jamba-sg-fair/serve.sh sg
```

For the ordinary TP baseline, stop the SG server and run the following command.

```bash
bash /mnt/data/jamba-sg-fair/serve.sh tp
```

Both modes use `NCCL_P2P_DISABLE=1`, FP16, TP size 4, expert parallelism and eager execution. SG adds only `--enable-sg-parallel --sg-rotate-roles --tensor-parallel-gate-size 2 --tensor-parallel-ssm-size 2`. The original command supplied for this comparison already included these four options. The launcher leaves the model length, batch limits and backend selection at their defaults. Both modes use the same checkpoint.

## Results

All numbers below are end-to-end output tokens per second, including prompt processing. Each test used four NVIDIA RTX A6000 GPUs and checkpoint `ai21labs/Jamba-v0.1` at revision `9efd11575ba791d9e3d25d4c8b670e78506b2df7`. The previous SG version used all-to-all from vLLM checkout `55ce7fbc3c8dcb1c94c0254c54af14d65f9ca611`. The updated SG run used standard projection kernels and three separate RMSNorm calls. The server runs preceded a shared fix for padded prefill cache indices, described below. This comparison cannot isolate the speed contribution of an individual change.

| Concurrent requests | Ordinary TP | Previous rotated SG | Updated rotated SG | Updated SG vs TP |
|---:|---:|---:|---:|---:|
| 1 | 24.70 | 27.91 | 30.99 | +25.5% |
| 2 | 43.46 | 46.34 | 50.76 | +16.8% |
| 4 | 77.30 | 79.00 | 79.56 | +2.9% |
| 8 | 126.25 | 114.57 | 117.35 | −7.0% |
| 16 | 173.94 | 151.35 | 152.88 | −12.1% |
| 32 | 231.99 | 194.60 | 197.63 | −14.8% |

The observed crossover was between 4 and 8 concurrent requests. These measurements come from one server launch per layout and five timed waves per concurrency. Small differences may reflect run-to-run variability. Actual scheduler batch sizes can vary at fixed client concurrency.

The local HTTP client used 378 distinct prompts drawn from 126 vLLM documentation files, 128 input tokens, 16 greedy output tokens and one warmup wave per concurrency. It issued a separate request per prompt, measured until all responses in the wave arrived and reported the median throughput. There were 315 timed requests per layout. A pilot with highly repetitive prompts produced a single distinct continuation and was excluded from timing. GenAI-Perf and the user's dataset may give different results.

## Numerical checks

The separate logits check covered four short text prompts, four greedy steps each and 65,536 vocabulary entries per step. All 16 token IDs agreed across all three servers. All 1,048,576 raw logits agreed exactly between the previous and updated SG servers on this check. Compared with ordinary TP, both SG variants had RMSE 0.008371 and maximum absolute difference 0.113281. **The FP16 comparison exceeds the 0.001 target.** A repeat of TP against an earlier independent TP launch on the same four prompts gave RMSE 0.006798. This shows variation in the baseline and does not establish a cause for the SG differences.

On the separate set of 315 timed requests, updated SG matched all 16 generated tokens on 293 sequences against TP and 308 against previous SG. The first generated token matched TP on 314 requests and previous SG on all 315.

## Reproducing the measurements

The package includes the cumulative source patch, both launch modes, the tokenized inputs, per-wave timings and outputs, raw validation logits, and selected server log lines for configuration and request checks. The package contains no model weights. Recompute the tables from the included data using `/vllm/.venv/bin/python /mnt/data/jamba-sg-fair/summary.py`.

To run fresh tests in this workspace, use a separate directory so the saved results remain intact. This expects the local checkpoint cache at `/tmp/huggingface-cache` and the original Git object named above. The input file is included for identical prompt selection. The optional `prepare_inputs.py` can regenerate it from the same documentation checkout.

```bash
cd /vllm
RUN=$(mktemp -d)
cp /mnt/data/jamba-sg-fair/{*.py,inputs.json} "$RUN/"
.venv/bin/python "$RUN/prepare_previous.py"
.venv/bin/python "$RUN/run_validation.py" legacy tp rotated
.venv/bin/python "$RUN/summary.py"
```

The validation script uses loopback port 18051 and adds `--logprobs-mode raw_logits --max-logprobs -1` to all three servers. Only the separate correctness request asks for logits. The timed requests never request them. vLLM selected the Triton MoE and FlashAttention backends for all three configurations. See `server-configs.json` for the recorded arguments and `comparison.json` for unrounded results.

## RMSNorm verification

`verify_norm.py` runs the actual mixer transformation with identity projections and separate PyTorch RMSNorm modules on the CPU. For both TP and SG, it checks the order and count of calls, checks the shapes (4 × 256, 4 × 16, 4 × 16) and compares all three results to an independent calculation. The server measurements used the actual model and GPU implementations.

```bash
cd /vllm
CUDA_VISIBLE_DEVICES='' PYTHONPATH=/vllm .venv/bin/python /mnt/data/jamba-sg-fair/verify_norm.py
```

## Padded cache indices

A small FP32 Jamba test uncovered an existing prefill bug in both layouts. With a context length of 64, vLLM padded block table rows to two entries. The scan kernel read the two consecutive entries `[1, 0]` instead of the first column `[1, 3]` for two simultaneous prompts. This skipped a real request as if it were padding. Packing that column once when creating or updating the metadata restores the expected state. TP and SG use the same fix. With unpadded rows the operation reuses the original storage.

The full checkpoint server measurements above used the default 262,144-token context. The 64-token fixture checks a different configuration. The cache fix was verified separately on that fixture. It does not establish that the full checkpoint FP16 RMSE has improved.

To run the focused regression checks in this workspace, use the following commands. The end-to-end test runs the engine loop in the caller so that the two fixture requests enter the scheduler together. The model still runs in separate GPU workers. The serving measurements above use the normal vLLM engine configuration.

```bash
cd /vllm
export HF_HOME=/tmp/vllm-sg-review-hf HF_HUB_OFFLINE=1
export VLLM_SKIP_P2P_CHECK=0 NCCL_P2P_DISABLE=1 VLLM_USE_V2_MODEL_RUNNER=0
export NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee VLLM_WORKER_MULTIPROC_METHOD=spawn
.venv/bin/python -m pytest -q tests/v1/attention/test_mamba_update_block_table.py tests/v1/core/test_kv_cache_utils.py tests/kernels/mamba/test_mamba_ssm.py -k 'test_mamba_update_block_table or test_kv_cache_utils or test_sg_projection or test_selective_scan_varlen'
VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv/bin/python -m pytest -q tests/v1/e2e/general/test_mamba_sg_parallel.py
```
