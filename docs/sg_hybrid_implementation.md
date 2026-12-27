# SSM/gate split for Mamba-2 and GDN hybrids: implementation record (phase A, 2026-12-25)

Implements `docs/sg_hybrid_design.md` PRs 1-4 and 6-7 on the fork branch `mmp/sg-hybrid`
(`anuragdutt/vllm`, commits `26ee0b8` Nemotron, `2f89270` fixture fix, `e3da419` Qwen3.5, `45d17a0` text-only
Qwen3.5 hybrid helpers, `fe5e45a` + `d000468` loader subclass, `9bf074a` MRO fix, `dd8b0f6` test report), on top of Hazem's
Dec 19-21 WIP (`bb2a9c1`). Developed and validated on ai-orion (4x V100 SXM2 32 GB, float16); see
`hpc/orion/README.md` for the environment.

## What was built

| area | files (fork) | content |
|---|---|---|
| core package | `vllm/model_executor/layers/mamba/sg/{__init__,shards,core,registry}.py` | `ShardMap` (gated axis: total, unit, bundle), `RowWindow` (row range of a packed checkpoint tensor incl. block scales), `role_sharded_weight_loader`, `SGExchange(MambaSGExchange)` with `join` (pair PRODUCT), `role_reduce` (role-group SUM), `tail` (join -> post-join -> out_proj -> reduce -> bias), quant-aware `make_column_proj` / `make_row_proj`, `SGGateMixerBase`, custom op `vllm::sg_join_project`; `SGFamily` registry (`mamba1`, `mamba2`, `gdn`) |
| Mamba-2 | `sg/mamba2.py`; hooks in `mamba_mixer2.py` | `MambaMixer2SG` (SSM role: stock constructor with role `tp_size/tp_rank`, `[x\|B\|C\|dt]` projection through a row window, `z_offset = 0`, stock recurrence op, zero-initialised `y`), `MambaMixer2Gate` (z shard, grouped norm, out_proj shard), `SGGroupedRMSNorm` (gate-less grouped statistic, torch), `make_mamba2_mixer`. Stock hooks: optional `tp_size/tp_rank`, factories `_make_in_proj/_make_out_proj/_make_norm`, role loaders for `A/D/dt_bias`, `z_offset`, state shape from `self.tp_size` |
| Nemotron-H | `models/nemotron_h.py` | exchange per `M` layer (rotation by position among the Mamba layers), gate-rank weight filter (`in_proj.`, `out_proj.`, `norm.` only), scheduler state shape from the SSM size |
| GDN | `sg/gdn.py`; hooks in `gdn/base.py`, `gdn/qwen_gdn_linear_attn.py` | `QwenGDNAttentionSG` (SSM role: `[q\|k\|v]` projection, `in_proj_ba`, conv, recurrence op, per-head norm **before** the join), `QwenGDNGate` (z shard via `shard_remap={3: 0}` of the stacked `in_proj_z`, silu/sigmoid gate), `make_gdn_mixer`. Hooks: optional `tp_size/tp_rank` on the base class, factories take the role, `_make_out_proj`, role loaders for `A_log/dt_bias` |
| Qwen3.5 | `models/qwen3_5.py`, `models/qwen3_next.py`, `models/registry.py` | exchange per `linear_attention` layer, weight filter (z only on gate ranks, no z on SSM ranks), SSM-size state shape; under sequence-parallel MoE a split layer **chunks** its already-complete mixer output instead of reduce-scattering TP partials; text-only `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM` registered (used by the test fixture) |
| config | `config/model.py`, `config/compilation.py` | allow-list and divisibility through the registry (Mamba-1 rules unchanged; equal roles and head/group divisibility for the new families); `--sg-custom-projections` refused outside Mamba-1; the join op is a splitting op for piecewise graphs |
| tests | `tests/v1/e2e/general/test_sg_hybrid_parallel.py` | CPU: shard admission tables, row-window rules, exchange geometry at 1+1 / 2+2 / 4+4, registry; GPU: Nemotron-H random fixture in **fp32**, TP 2 and TP 4, split fixed and rotated vs stock TP, full-vocabulary logit RMSE < 1e-4 and identical tokens; Qwen3.5-MoE text-only fixture in **fp16** (the FLA chunk kernel refuses fp32) with thresholds calibrated on the TP-vs-TP noise; ownership asserts (`ssm_layer_indices`) |
| custom all-reduce (2026-12-26) | `csrc/custom_all_reduce.cuh`, `csrc/libtorch_stable/{custom_all_reduce.cu,ops.h,torch_bindings.cpp}`, `vllm/_custom_ops.py`, `vllm/distributed/device_communicators/{custom_all_reduce.py,cuda_communicator.py}`, `vllm/distributed/parallel_state.py`, `vllm/model_executor/layers/mamba/mamba_sg.py` | the IPC custom all-reduce kernel gains a PRODUCT reduction (`ReductionOp` template parameter, fp32 accumulation, one rounding) and a `reduce_op` argument on the stable-ABI op (older binaries keep SUM: `custom_ar_supports_reduce_op()`); `CudaCommunicator` enables it for the `mamba_pair` / `mamba_branch` groups and offers `all_reduce_with_op(input, op, out)` with the PyNCCL fallback; `graph_capture()` registers those groups' graph buffers; `MambaSGExchange._reduce` routes through it, so the pair join and the role sum of every mixer family run on the same NVLink fast path as TP's all-reduce |
| tests (custom all-reduce) | `tests/distributed/test_sg_custom_all_reduce.py` | 2 GPUs: the kernel's SUM and PRODUCT against torch.distributed, fp16 and fp32, eager and graph-replayed; 4 GPUs: a 2+2 split initialised through `initialize_model_parallel`, join and role sum through the exchange, fixed and rotated, eager and CUDA graph, with PyNCCL monkeypatched to fail where the custom kernel is expected |

Hazem's three Mamba-1 files are untouched; his test suite still passes (8/8 on orion).

## Deviations from the design document, with reasons

- **Equal roles are enforced per family** (in `SGExchange.__init__` and the registry), not globally in `ParallelConfig`
  (design H8), so Hazem's uneven Mamba-1 layouts (3+1) and his CPU test keep working.
- **No fence against sequence-parallel MoE** (design H9/R8). Nemotron's MoE chunks and all-gathers inside the layer, so
  it needs nothing; Qwen3.5's decoder layer reduce-scatters the mixer output under SP, which the split replaces by a
  plain sequence chunk of its replicated output. EP can therefore stay on for the sweeps.
- **GDN parity is tested in fp16**, not fp32: `ChunkGatedDeltaRuleFunction does not support float32`. The test
  measures TP-vs-TP noise (same TP, different prefill chunking) and requires the split within 3x that noise plus a
  floor, and top-1 agreement; the Nemotron test keeps the fp32 1e-4 criterion.
- **`SGGroupedRMSNorm` is plain torch** (fp32 statistic, weight multiply in the input dtype), not the Triton
  `rms_norm_gated` kernel; it mirrors `Mixer2RMSNormGated.forward_native` exactly and is cheap.
- **Runner pins (H11) left as they are**: the WIP's `UNIFORM_BATCH` floor and `reorder_batch_threshold = 1` are the
  right values for Mamba-2 and GDN too; only the class names in the log mention Mamba-1.
- **Row windows and shard remaps live in a `MergedColumnParallelLinear` subclass** (`SGMergedColumnParallelLinear`),
  not in wrapped parameter loaders as the design sketched: `AutoWeightsLoader` calls the layer's own `load_weights`,
  which validates the stacked shard id before any parameter loader runs (found on the real Qwen3.5 checkpoint:
  "Shard id should be between 0 and 0. Got shard id 3").
- **Text-only `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM` are registered and made `IsHybrid`** (shared
  `Qwen3_5HybridStateMixin`), so the hybrid block-size alignment runs for them; the GDN test fixture is text-only.
- **`join_gather` (PR 9) and phase B (PR 10) not built.** Hazem's branch has not moved.

## Validation so far (orion, V100, see `results/bench/` and the test logs)

| check | result |
|---|---|
| CPU unit tests | 7 passed |
| Nemotron-H fixture, fp32, TP 2: TP vs 1+1 fixed vs 1+1 rotated | passed (RMSE < 1e-4, tokens identical, ownership `[[3],[0,5]]` rotated) |
| Nemotron-H fixture, fp32, TP 4: TP vs 2+2 fixed vs 2+2 rotated | passed (ownership `[[3],[3],[0,5],[0,5]]` rotated) |
| Nemotron 3 Nano 30B-A3B, fp16, eager: split2p2rot, split2p2 | served; same answers as TP-4 (`results/bench/prompt_check_20261225T215557Z.md`) |
| Nemotron 3 Nano, fp16: split1p1, tp2 | out of memory on 2x 32 GB (63 GB of weights); not a split issue |
| Qwen3.5-MoE fixture, fp16, TP 2 / TP 4: TP vs 1+1 / 2+2, fixed and rotated | passed (within 3x the TP-vs-TP noise, top-1 agreement, ownership `[[1],[0,3]]` / `[[1],[1],[0,3],[0,3]]` rotated) |
| Qwen3.5-35B-A3B, fp16, eager: split2p2rot, split2p2 | served; same answers as TP-4; KV cache 479,232 tokens at 2+2 rotated (`results/bench/prompt_check_20261225T225744Z.md`) |
| Nemotron 3 Nano, fp16, CUDA graphs (`FULL_AND_PIECEWISE`), tp4 | served; same answers as eager; 789 s startup (torch.compile), capture 8 s |
| Nemotron 3 Nano, fp16, CUDA graphs, split2p2rot | served; coherent answers (fp16 graph-vs-eager wording differs on the second prompt); 1389 s startup (torch.compile), capture 9 s; KV cache 827,392 tokens (`results/bench/prompt_check_20261225T231120Z.md`) |
| Nemotron-H fixture rerun with the final loader code, fp32, TP 2 + TP 4 | 2 passed |
| Qwen3.5-35B-A3B, fp16, CUDA graphs, split2p2rot | served; same answers as eager and TP-4; 1033 s startup (torch.compile), capture 9 s; KV cache 459,434 tokens (`results/bench/prompt_check_20261225T233824Z.md`) |
| Qwen3.5-35B-A3B, fp16, CUDA graphs, tp4 | served; 667 s startup; KV cache 513,117 tokens |
| custom all-reduce kernel, 2 GPUs: SUM and PRODUCT, fp16 + fp32, eager + graph (`test_sg_custom_all_reduce.py`) | passed (orion, 2026-12-26) |
| 2+2 split groups through `MambaSGExchange._reduce`, fixed + rotated, eager + graph, PyNCCL forbidden | 2 passed |
| Mamba-2.8B prompt check, CUDA graphs: tp4 vs split2p2rot vs split2p2 | identical outputs (`results/bench/prompt_check_20261226T123141Z.md`); servers log `['CUSTOM', 'PYNCCL']` for `mamba_pair:0`, `mamba_branch:0` and `tp:0` |
| Nemotron-H-8B-Base-8K (dense Mamba-2 hybrid), fp16, eager: tp4 vs split2p2rot vs split2p2 | identical outputs (`results/bench/prompt_check_20261227T072434Z.md`), servers up in 71-97 s (2026-12-27) |
| Qwen3.5-9B (dense GDN hybrid, VL checkpoint on text prompts), fp16, eager: tp4 vs split2p2rot vs split2p2 | identical outputs (`results/bench/prompt_check_20261227T072950Z.md`), servers up in 163-194 s |

## KV capacity at equal memory budget (graph mode, max_model_len 4096, gpu_memory_utilization 0.90, no EP)

| model | tp4 | split2p2rot | ratio |
|---|---|---|---|
| Nemotron 3 Nano 30B-A3B (fp32 Mamba state) | 868,864 tokens (212x), attention block 1056 | 827,392 tokens (202x) | 0.95 |
| Qwen3.5-35B-A3B | 513,117 tokens (125x), attention block 528 | 459,434 tokens (112x), attention block 1056 | 0.90 |
| Nemotron-H-8B-Base-8K, dense Mamba-2 hybrid, fp16, graphs | 1,605,632 tokens | 1,581,056 tokens | 0.98 |
| Qwen3.5-9B, dense GDN hybrid, fp16, graphs | 1,711,010 tokens | 1,560,576 tokens | 0.91 |

The split's page per layer is twice the TP page (SSM ranks hold a 2x state slice), but under rotation each rank
owns only half of the mixer layers, so the per-request state footprint is about the same as under TP; the 5-10%
loss is the doubled attention block (`_align_hybrid_block_size`) and gate-rank memory that the allocator leaves
unused (design R12). `scripts/sg/run_bench.sh` records these numbers per sweep cell in `kv_capacity.json`.

## How to run

```
# unit tests (inside the hold job; the CPU subset also runs there)
cd ~/multi_modal_parallelism && bash hpc/orion/on_orion.sh bash -c 'cd vllm_fork && python -m pytest tests/v1/e2e/general/test_sg_hybrid_parallel.py -q'
# serving
bash scripts/sg/serve.sh split2p2rot nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16     # or Qwen/Qwen3.5-35B-A3B
EXTRA="--enable-expert-parallel" bash scripts/sg/serve.sh split2p2rot Qwen/Qwen3.5-35B-A3B
# the agreed concurrency sweep (spec_bench, OSL 128, ignore_eos, graphs on, EP on, 1..256 with scaled request counts)
bash scripts/sg/sweep.sh nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 tp4 split2p2 split2p2rot
bash scripts/sg/sweep.sh Qwen/Qwen3.5-35B-A3B tp4 split2p2 split2p2rot
```

Nemotron 3 Nano does not fit two V100s in fp16 (63 GB of weights), so the 1+1 / TP-2 cells exist only in the fixture
tests on this hardware; Qwen3.5-35B-A3B (72 GB) likewise.
