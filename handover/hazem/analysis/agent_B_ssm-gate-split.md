# `hazem/ssm-gate-split` (5ff671d, 2026-11-22): what the code does

Scope: the single commit `5ff671d` on top of upstream vLLM `3034c8d38` (= `hazem/main`). Stand-alone lineage; not an ancestor of `ssm-gate-split-2` / `switch-ssm-gate`. All citations are `path:line` in the branch tree (`git show hazem/ssm-gate-split:<path>`); stock files are marked `(main)`. "(inference)" marks anything not read directly from the code.

## Executive summary

- Adds three `ParallelConfig` fields / CLI flags: `--enable-mamba-sg-tp`, `--tensor-parallel-size-gate G`, `--tensor-parallel-size-ssm S`, validated as `G >= 1`, `S >= 0`, `S == 0` only with `G == 1` ("gate-only experiment"), `G + S == tensor_parallel_size` (`vllm/config/parallel.py:124-129, 447-468`). The Mamba model additionally requires `intermediate_size % G == 0` and `% S == 0`, `--enforce-eager`, no ubatching, no speculative decoding, V1 runner (`vllm/model_executor/models/mamba.py:118-139`).
- Roles are positional inside each TP group: TP ranks `[0, G)` are gate ranks, `[G, TP)` are SSM ranks (`vllm/distributed/parallel_state.py:1388-1396`). One extra NCCL group coordinator `mamba_branch_tp` is created whose sub-groups are `ranks[:G]` and `ranks[G:]` of every TP group, with `use_device_communicator=False` (plain NCCL; `parallel_state.py:1860-1875`). No pair group and no P2P exist on this branch. G and S may differ ("independent TP": e.g. 1+2, 3+2, 4+2 are accepted by the tests).
- The join `y * silu(z)` is realised as an all-reduce SUM over the **full TP group** of a per-step fp32 workspace `[T, 2, I]`: each rank writes `log|v|` and `signbit(v)` of its own channel slice (gate ranks: `v = silu(z)`; SSM ranks: `v = y` from the scan with `z=None`) at its absolute channel offset, zeros elsewhere; after the SUM each SSM rank reads its own slice, takes `exp()` and negates where the sign count `== 1` (`vllm/model_executor/layers/mamba/mamba_utils.py:31-53`). Gate ranks compute no product (`output_dtype=None` returns `None`).
- Gate ranks hold only their `[I/G, H]` slice of the z-half of `in_proj`; SSM ranks hold `[I/S, H]` of the x-half, conv1d, `x_proj` (input-sharded, all-reduce over the S-rank SSM group), `dt_proj`, `A`, `D`, `out_proj` (`[H, I/S]`, all-reduce over the SSM group) and both recurrent states sharded S ways (`mamba_mixer_ssm.py:94-164, 488-494`). Nothing is replicated across roles; the gate-side GEMM is the only gate-rank work.
- Per block and per segment (prefill or decode) an SSM rank runs: `x_proj` AR over S ranks -> product AR over G+S ranks -> (once per block) `out_proj` AR over S ranks -> broadcast of the `[T, H]` block output from TP rank `G` to the whole TP group (`mamba_utils.py:56-61`, `mamba_mixer_ssm.py:374, 402-407, 460-465, 473, 476-477`). Pure-decode step: 4 sequential communication steps on SSM ranks, 2 on gate ranks (stock TP: 2). Mixed prefill+decode step: 6 / 3.
- Bytes: the product AR carries `2 * I * 4 B` per token on every rank regardless of its shard width (Mamba-2.8B, I=5120: 40 KB/token; Falcon-Mamba-7B, I=8192: 64 KB/token) versus the stock `out_proj` AR of `H * 2 B` (5 KB / 8 KB per token). It is the zero-padded all-reduce variant the Nov-1 design doc rejected, in fp32 and with two fields per channel.
- The scan kernels are called with `z=None` so they return the ungated SSM output (`ops/mamba_ssm.py:844-847 (main)`; the decode kernel's `out *= z * sigmoid(z)` at `:453-454 (main)` is compiled out via `HAS_Z`). The gate is applied after the scan, outside the kernels, by the log-domain reduce.
- `linear.py` gains a `tp_group: GroupCoordinator | None` argument on `LinearBase`/`ColumnParallelLinear`/`MergedColumnParallelLinear`/`RowParallelLinear`; sharding (`self.tp_rank/self.tp_size`) and the row-parallel all-reduce / column all-gather use that group via raw `torch.distributed` calls on `tp_group.device_group` (`vllm/model_executor/layers/linear.py:50-57, 294-295, 577-585, 1716-1720`). Weight loaders already shard by `self.tp_rank` (`:547, :813, :1677`), so the branch rank is used.
- Model weights are split at load time in `MambaForCausalLM.load_weights`: `in_proj.{weight,bias}` rows `[I:2I]` go to gate ranks, `[:I]` to SSM ranks; gate ranks skip `A, D, conv1d, x_proj, dt_proj, *_layernorm` and (when `S > 0`) `out_proj` (`mamba.py:305-345`).
- State lives only on SSM ranks: `MambaMixerSSM` is a `MambaBase` (spec shapes use `S`), `MambaMixerGate` is a plain `PluggableLayer`, so gate workers report no KV-cache spec and get zero cache groups; `kv_cache_utils.py:1807-1814, 2018-2019, 2161-2166` make the scheduler use a cache-owning worker's config and exclude cache-free workers from `min_num_blocks`.
- Batch reordering is kept in lockstep: `_may_reorder_batch` no longer returns early when there are zero cache groups (`gpu_model_runner.py:1126-1141`), and a gate worker gets `reorder_batch_threshold = 1` (`:7133-7136`). Gate workers build a tiny `MambaGateBatchMetadata(num_decode_tokens, num_prefill_tokens)` from the same CPU inputs (`query_start_loc.cpu`, `num_computed < num_prompt`, `optimistic_seq_lens_cpu`) and the same new function `split_mamba_decodes_and_prefills` that the Mamba1 metadata builder now uses (`gpu_model_runner.py:2293-2312`, `mamba_attn.py:38-62, 420-438`). This is the fix for the July F2 batch-reorder corruption.
- Only `models/mamba.py` is wired (Mamba and FalconMamba via `is_falcon_mamba`); `jamba.py` is untouched (0 diff lines) and still instantiates stock `MambaMixer`.
- Tests: config/CLI validation (`tests/config/test_mamba_sg_tp.py`), role mapping / lifecycle with monkeypatched groups and a CPU emulation of the log/sign all-reduce on 8 channels incl. `0`, `-0.0` and negative values for (G,S) in {(1,2),(2,2),(4,2),(2,4)} (`tests/distributed/test_mamba_sg_tp_rank.py`), and one cache-free-worker KV-config test. No GPU, no end-to-end, no comparison against stock `MambaMixer`.
- Extra runtime cost beyond the collectives: a `torch.empty((T, 2, I), fp32)` workspace per `execute_model` (`gpu_model_runner.py:1117-1124, 4417-4420`), `packed.zero_()` plus ~8 elementwise kernels per layer per segment, and the raw `torch.distributed` collectives bypass vLLM's custom all-reduce.
- Visible risks: the two roles must independently agree on `(num_decode_tokens, num_prefill_tokens)` or the product AR shapes mismatch (no runtime cross-check); `MambaMixerGate` asserts if it ever sees batch metadata without the workspace (`mamba_mixer_gate.py:160`); `-inf + inf` NaN if a factor overflows; the `ensure_model_parallel_initialized` re-entry check reads `get_current_vllm_config()` and would raise if re-entered outside a config context; the SSM-leader broadcast also re-sends to SSM ranks that already hold the result; the lifecycle unit test constructs `ParallelConfig(tensor_parallel_size=4)` without patching `device_count` (inference: fails on CUDA hosts with < 4 GPUs).

---

## 1. Flags, config fields, validation, propagation

**Fields** (`vllm/config/parallel.py:124-129`):
```
enable_mamba_sg_tp: bool = False
"""Enable the Mamba gate and SSM tensor-parallel split configuration."""
tensor_parallel_size_gate: int | None = None
tensor_parallel_size_ssm: int | None = None
```

**Validation** in `ParallelConfig._validate_parallel_config` (`parallel.py:447-468`, a pydantic `model_validator(mode="after")`):
- disabled + any size set -> `ValueError("Mamba gate and SSM sizes require enable_mamba_sg_tp")`;
- enabled + a size missing -> `"Both tensor_parallel_size_gate and tensor_parallel_size_ssm are required ..."`;
- `gate < 1 or ssm < 0 or (ssm == 0 and gate != 1)` -> `"Mamba split requires positive gate and SSM sizes, or gate=1 and SSM=0 for the gate-only experiment"`;
- `tensor_parallel_size != gate + ssm` -> `"tensor_parallel_size must equal the sum of ..."`.

**CLI** (`vllm/engine/arg_utils.py:474-476` EngineArgs fields; `:1017-1026` `--enable-mamba-sg-tp`, `--tensor-parallel-size-gate`, `--tensor-parallel-size-ssm` in the parallel argument group; `:2110-2112` forwarded into `ParallelConfig(...)`).

**Model-level validation** (`vllm/model_executor/models/mamba.py:118-139`, in `MambaModel.__init__`):
- `intermediate_size % gate` or (`ssm` and `intermediate_size % ssm`) -> `ValueError("Mamba intermediate size ... must be divisible by each active branch size")`;
- if `ssm`: `not enforce_eager or parallel_config.use_ubatching or speculative_config is not None or vllm_config.use_v2_model_runner` -> `ValueError("Mamba split communication requires --enforce-eager and the V1 GPU model runner, without microbatching or speculative decoding")`;
- `vocab_padding = lcm(DEFAULT_VOCAB_PADDING_SIZE, tensor_parallel_size)` (`:139`) passed to `VocabParallelEmbedding(..., padding_size=vocab_padding)` (`:151-155`) and `ParallelLMHead(..., padding_size=self.backbone.embeddings.padding_size)` (`:230-235`), so odd TP sizes such as 3 = 1+2 or 5 = 3+2 still divide the padded vocabulary.

**Propagation to the distributed layer**: `initialize_model_parallel` reads `parallel_config` via `get_current_vllm_config()` and sets `_MAMBA_SG_TP_SIZES = (gate, ssm)` (`parallel_state.py:1379-1385, 1860-1861`). `ensure_model_parallel_initialized` adds a re-entry consistency check: `requested_sizes != _MAMBA_SG_TP_SIZES -> ValueError("Mamba gate/SSM configuration differs from initialized state")` (`:2044-2051`). `destroy_model_parallel` resets both globals and destroys the branch group (`:2149-2157`).

**Runner-level derived flags** (`vllm/v1/worker/gpu_model_runner.py:469-478`): `is_mamba_gate_worker = enable_mamba_sg_tp and get_mamba_sg_tp_info().role == "gate"`; `mamba_split_width = hf_config.intermediate_size if enable_mamba_sg_tp and tensor_parallel_size_ssm else 0` (0 disables the workspace, i.e. in gate-only mode).

## 2. Process groups and roles

- Globals `_MAMBA_SG_TP_SIZES: tuple[int,int] | None`, `_MAMBA_BRANCH_TP: GroupCoordinator | None` (`parallel_state.py:1366-1367`).
- `MambaSGTPInfo(enabled, role: "gate"|"ssm"|None, rank, size)` NamedTuple, "rank is within the split, not node-local" (`:1370-1376`).
- Role assignment (`:1388-1396`):
  ```
  tp_rank = get_tp_group().rank_in_group
  ...
  if tp_rank < gate:
      return MambaSGTPInfo(True, "gate", tp_rank, gate)
  return MambaSGTPInfo(True, "ssm", tp_rank - gate, ssm)
  ```
  So gate ranks come first in every TP group (same convention as July's code; opposite to the Nov-1 design note which put SSM ranks first). The driver (TP rank 0) is therefore a gate rank.
- Group creation (`:1860-1875`), immediately after `_TP`:
  ```
  if ssm_size:
      _MAMBA_BRANCH_TP = init_model_parallel_group(
          [branch for ranks in group_ranks for branch in (ranks[:gate_size], ranks[gate_size:])],
          get_world_group().local_rank, backend,
          group_name="mamba_branch_tp", use_device_communicator=False)
  ```
  One `GroupCoordinator` whose `group_ranks` list contains, for every TP group, the gate sub-list (size G) and the SSM sub-list (size S). `GroupCoordinator.__init__` creates a NCCL + gloo `ProcessGroup` per sub-list and each process keeps the one it belongs to (`:435-452`). `use_device_communicator=False` means no pynccl/custom-allreduce device communicator: all collectives on this group are plain `torch.distributed` NCCL calls.
- `get_mamba_branch_tp_group()` returns `_MAMBA_BRANCH_TP`, or the full TP group when `S == 0` (`:1399-1405`).
- Size getters `get_mamba_gate/ssm_tensor_model_parallel_world_size()` (`:2106-2117`) and rank getters (`:2125-2141`; the rank getters are unused in the tree, only the size getters are called: `mamba_utils.py:60`, `mamba_mixer_ssm.py:490`).
- There is **no pair group and no send/recv** anywhere on this branch. Cross-role communication uses `get_tp_group().device_group` (the stock TP NCCL process group) directly.
- "Independent tensor parallelism": G and S are independent except for `G + S == TP` and divisibility of `I`. The mixers compute shard widths as `divide(I, branch.world_size)` and an absolute `channel_offset = rank_in_group * width` (`mamba_mixer_gate.py:61-63`, `mamba_mixer_ssm.py:95-96`); the join aligns the two roles' slices by that absolute channel index (section 3), so `G != S` works without any resharding.

## 3. The "signed log-domain product aligned by channel"

Code (`vllm/model_executor/layers/mamba/mamba_utils.py:28-53`):
```python
MAMBA_SPLIT_COMMUNICATION_KEY = "mamba_split_communication"

def mamba_split_all_reduce_product(local, workspace, channel_offset, output_dtype=None):
    """Reduce one channel shard and optionally return its gated product."""
    width, num_tokens = local.shape
    packed = workspace[:num_tokens]
    packed.zero_()
    shard = packed.narrow(-1, channel_offset, width)
    value = local.T.float()
    # Unowned channels contribute zero. Owned zeros contribute -inf to
    # the log field. Each channel has one gate and one SSM contribution.
    torch.log(value.abs(), out=shard[:, 0])
    shard[:, 1].copy_(value.signbit())
    torch.distributed.all_reduce(packed, group=get_tp_group().device_group)
    if output_dtype is None:
        return None

    log_magnitude, negative_count = shard.unbind(dim=1)
    magnitude = log_magnitude.exp()
    return torch.where(negative_count == 1, -magnitude, magnitude).to(output_dtype).T
```
and the follow-up (`:56-61`):
```python
def broadcast_mamba_split_output(output):
    """Copy the SSM leader's projected hidden states to every TP worker."""
    assert output.is_contiguous()
    get_tp_group().broadcast(output, src=get_mamba_gate_tensor_model_parallel_world_size())
```

Mechanics:
- `workspace` is the runner-allocated fp32 tensor `[num_tokens_unpadded, 2, I]` (`gpu_model_runner.py:1117-1124`) placed in `forward_context.additional_kwargs["mamba_split_communication"]` once per `execute_model` (`:4417-4420`). It is shared by all layers and both segments; every call re-zeroes the first `T` rows.
- `local` is channel-major `[width, T]`: on gate ranks `F.silu(gate_p.float())` / `F.silu(gate_d.float())` (`mamba_mixer_gate.py:142-143, 150-151`); on SSM ranks the raw scan output `scan_out_p` / `scan_outputs_d` (`mamba_mixer_ssm.py:403-404, 461-462`), i.e. `y_k = SSM(x)_k + D_k x_k` without the gate because the kernels are called with `z=None` (`:388` passes `None` in the `z` slot of `selective_scan_fn`; `:452` `z=None` for `selective_state_update`). Stock behaviour for reference: `ops/mamba_ssm.py:844-847 (main)` `if z is None: return delta  # output written inplace to delta`, decode kernel `:453-454 (main)` `if HAS_Z: out *= z * tl.sigmoid(z)` under the heuristic `HAS_Z = z_ptr is not None` (`:226`).
- Field 0 of the packed buffer gets `log|v|`, field 1 gets `signbit(v)` (1.0 for negative, including `-0.0`), both only in the rank's `[channel_offset, channel_offset+width)` slice. All other channels stay 0 (`packed.zero_()`), which is the additive identity for both fields.
- The collective is `torch.distributed.all_reduce` with the default op **SUM** over **the full TP device group** (G + S ranks). Because every channel `k` is owned by exactly one gate rank and exactly one SSM rank, the sum per channel is `log|y_k| + log|g_k|` and `[y_k<0] + [g_k<0]` in {0,1,2}.
- Each SSM rank then reads back only its own slice: `exp(log sum) = |y_k g_k|`, negative iff the sign count is exactly 1, cast to `output_dtype` (the model dtype, from `output.dtype` at `mamba_mixer_ssm.py:404, 462`) and transposed back to `[width, T]`. Gate ranks call it with `output_dtype=None` and get `None` (they do not need the product; `mamba_mixer_gate.py:142, 150`).
- Alignment "by channel": gate rank `j` fills channels `[j*I/G, (j+1)*I/G)`, SSM rank `i` fills `[i*I/S, (i+1)*I/S)`, both indices into the same `I`-wide channel space defined by the checkpoint's `in_proj` row order (gate rows `[I, 2I)` renumbered to `[0, I)` by the model loader, section 6). This is why `G != S` needs no gather or permutation.
- Numerical safeguards present: fp32 for log/sign/exp regardless of model dtype; `log(0) = -inf` so a zero factor yields `exp(-inf) = 0` ("Owned zeros contribute -inf to the log field"); sign carried exactly as a small integer count. Not handled: an infinite factor paired with a zero partner gives `-inf + inf = NaN`; no clamp. Rounding: `exp(log a + log b)` in fp32 has relative error of order `(|log a| + |log b|) * 2^-24`, far below bf16 resolution; the unit test demands bit-exact bf16 equality on small integers and passes by construction.
- Shape agreement is implicit: both roles must call this with the same `num_tokens` for the same segment, in the same order (prefill segment first, then decode: `mamba_mixer_gate.py:140-154`, `mamba_mixer_ssm.py:355-465`). Nothing checks it at runtime.

## 4. Data flow of one Mamba block, per role

Notation: `H` = hidden, `I` = intermediate (d_inner), `N` = state size, `R` = dt_rank, `K` = conv kernel, `T` = tokens in the segment. `AR_k[shape]` = all-reduce SUM over a k-rank group. Configuration used by the tests and the one shown below: TP = 4, G = 2, S = 2 (the CLI test parses `-tp 4 --enable-mamba-sg-tp --tensor-parallel-size-gate 2 --tensor-parallel-size-ssm 2`, `tests/config/test_mamba_sg_tp.py:57-76`).

### Weights held

| TP rank | role / branch rank | channels | parameters held per layer |
|---|---|---|---|
| 0 | gate 0 | `[0, I/2)` | `in_proj` z-half rows `[0, I/2)` -> `[I/2, H]` (+ bias slice). No `out_proj` (skipped, `mamba.py:342-343`). |
| 1 | gate 1 | `[I/2, I)` | `in_proj` z-half rows `[I/2, I)` -> `[I/2, H]`. |
| 2 | ssm 0 ("SSM leader", broadcast source) | `[0, I/2)` | `in_proj` x-half `[I/2, H]`, `conv1d` `[I/2, 1, K]`(+bias), `x_proj` `[R+2N, I/2]`, `dt_proj` `[I/2, R]`+bias, `A` `[I/2, N]` fp32 (= `-exp(A_log)`), `D` `[I/2]`, `out_proj` `[H, I/2]` (+ full bias, added only by branch rank 0), Falcon norms if any, conv+SSM state shards. |
| 3 | ssm 1 | `[I/2, I)` | same shapes, second half. |

Embedding and `lm_head` remain vocab-parallel over all 4 TP ranks (unchanged apart from padding).

### Decode step (every request contributes 1 token; `T` = number of requests)

| step | gate ranks 0,1 (`mamba_mixer_gate.py`) | SSM ranks 2,3 (`mamba_mixer_ssm.py`) | collective (op, group, shape) |
|---|---|---|---|
| input | `h [T,H]` replicated (output of previous block's broadcast + residual, norm in `MambaDecoderLayer`) | same | - |
| in_proj | `gate = in_proj(h)[0].T` -> `[I/2, T]` (`:109`) | `hidden_states_BC = in_proj(h)[0].T` -> `[I/2, T]` (`:294`) | none (column-parallel, no gather) |
| conv | - | `causal_conv1d_update(x_d, conv_state, ...)` in place via `state_indices_tensor_d` (`:424-433`) | - |
| x_proj / dt | - | `_ssm_transform`: `x_proj(x)` then split `dt,B,C` (`:215-220`), optional RMSNorms, `dt_proj` (`:234`) | **AR_2[T, R+2N]** over the SSM branch group (RowParallelLinear, `linear.py:1716-1720`) |
| scan | - | `selective_state_update(ssm_state, ..., z=None, ...)` -> `y_d [I/2, T]`, state updated in place (`:443-458`) | - |
| join | `mamba_split_all_reduce_product(silu(gate_d.float()), ws, off)` (`:150-152`) | `scan_outputs_d = mamba_split_all_reduce_product(y_d, ws, off, output.dtype)` (`:461-463`) | **AR_4[T, 2, I] fp32** over the full TP group |
| out_proj | - | `out = out_proj(ssm_shard)[0]` with `ssm_shard = y*g` transposed to `[T, I/2]` (`:472-473`) | **AR_2[T, H]** over the SSM branch group |
| output | `broadcast_mamba_split_output(output[:T])` (receive) (`:157`) | `output[:T] = out; broadcast_mamba_split_output(output[:T])` (`:475-477`) | **broadcast[T, H]** from TP rank 2 (`src = G`) over the TP group; ranks 0,1 receive; rank 3 receives a copy of what it already holds |

Communication steps per block: SSM ranks 4 (AR_2, AR_4, AR_2, bcast_4), gate ranks 2 (AR_4, bcast_4); the critical path has 4 dependent collectives. Stock TP-4 `MambaMixer`: 2 (AR_4 after `x_proj`, AR_4 after `out_proj`).

### Prefill step (`T` prefill tokens of `P` requests)

Identical structure with the prefill kernels: `causal_conv1d_fn(..., conv_states, has_initial_state, cache_indices=state_indices_tensor_p, query_start_loc_p, ...)` (`mamba_mixer_ssm.py:357-372`), `_ssm_transform` (AR_2), `selective_scan_fn(conv_out_p, ssm_state, dt, A, B, C, D.float(), None, dt_bias, delta_softplus=True, ...)` with `z=None` (`:380-400`), then the product AR_4 (`:402-407`), concat, `out_proj` AR_2, broadcast. Gate ranks: `silu(gate_p.float())` into the product AR (`:141-144`).

### Mixed step (decode + prefill in one batch)

Both roles process the prefill segment first, then the decode segment (`gate.py:140-154`; `ssm.py:355-465`), each segment with its own product AR, then the SSM side concatenates `[decode | prefill]` (`ssm.py:467-469`, `insert(0, ...)`) and does one `out_proj` AR and one broadcast. SSM ranks: 2x AR_2 + 2x AR_4 + AR_2 + bcast = 6; gate ranks: 2x AR_4 + bcast = 3.

### Profile / dummy runs (`attn_metadata is None`)

Gate: `assert workspace is None`; `output.zero_()` (`gate.py:111-119`). SSM: `output.copy_(out_proj(x)[0])`, i.e. only the branch-local AR_2 (`ssm.py:300-305`). No cross-role collective, so both roles stay consistent. `profile_run` allocates a max-size workspace only to reserve memory during the dummy run and deletes it afterwards without installing it in the forward context (`gpu_model_runner.py:6446-6451`).

### Where the output lands

`MambaDecoderLayer.forward` allocates `output = torch.empty_like(hidden_states, memory_format=torch.contiguous_format)` (`mamba.py:105`; stock had plain `empty_like`) so the broadcast's `is_contiguous()` assert holds; rows `[num_actual_tokens:]` are left uninitialised exactly as in stock.

## 5. State and cache

- Both Mamba-1 states live on SSM ranks only. `MambaMixerSSM(MambaBase, PluggableLayer)` keeps `self.kv_cache = (conv_state, ssm_state)` placeholders (`mamba_mixer_ssm.py:201`), `get_state_shape()` = `mamba1_state_shape(tp_world_size=get_mamba_ssm_tensor_model_parallel_world_size(), ...)` (`:488-494`), i.e. conv `[K-1, I/S]` (or `[I/S, K-1]` in DS layout) and temporal `[I/S, N]` per block; `MambaForCausalLM.get_mamba_state_shape_from_config` uses `tensor_parallel_size_ssm` when the split is active and `S > 0` (`mamba.py:279-289`).
- `MambaMixerGate(PluggableLayer)` is not an `AttentionLayerBase`/`MambaBase`, so the runner's `get_kv_cache_spec()` (which filters `static_forward_context` by `AttentionLayerBase`, `gpu_model_runner.py:7690-7727`) returns `{}` on gate workers. `MambaMixerGate` still registers itself in `static_forward_context[prefix]` (`gate.py:84-88`) because the custom op looks the layer up by name (`:197-205`).
- `vllm/v1/core/kv_cache_utils.py` changes:
  - `_project_kv_cache_groups_to_worker`: `if not worker_spec: return []` (`:2018-2019`) -> a cache-free worker gets no groups at all instead of groups with empty layer lists.
  - `get_kv_cache_configs`: `min_num_blocks = min((cfg.num_blocks for cfg in kv_cache_configs if cfg.kv_cache_groups), default=1)` (`:2161-2166`), so the cache-free worker's `num_blocks=1` placeholder (from `get_kv_cache_config_from_groups`, `:1361-1368`) no longer forces every worker to 1 block; its `num_blocks` is then overwritten with the minimum of the cache-owning workers (`:2167-2169`), matching the new test's `configs[0] == KVCacheConfig(num_blocks=10, kv_cache_tensors=[], kv_cache_groups=[])`.
  - `generate_scheduler_kv_cache_config`: takes the first config that has groups (`:1807-1814`) so the scheduler manages the SSM workers' Mamba blocks even though worker 0 (a gate rank) has none.
- Batch reordering lockstep:
  - stock `_may_reorder_batch` returned early when `len(kv_cache_groups) == 0`; the branch removes that guard (`gpu_model_runner.py:1126-1141`), leaving only `if self.reorder_batch_threshold is not None: reorder_batch_to_split_decodes_and_prefills(...)`.
  - `calculate_reorder_batch_threshold`: with no attention groups, `self.reorder_batch_threshold = 1 if self.is_mamba_gate_worker else None` (`:7133-7136`, comment "The cache-free gate worker must still pack tokens like Mamba1."). SSM workers get the Mamba1 builder's threshold, `_init_reorder_batch_threshold(1, use_spec_decode)` (`mamba_attn.py:198`), which stays 1 because speculative decoding is rejected by `mamba.py:129-138`.
  - Both roles therefore run the same deterministic permutation (`reorder_batch_to_split_decodes_and_prefills`, `vllm/v1/attention/backends/utils.py:663-740 (main)`) on the same `SchedulerOutput`.
- Gate-side metadata: in `_build_attention_metadata`, when there are zero cache groups and `is_mamba_gate_worker and num_scheduled_tokens is not None`, the runner returns `{MambaGateBatchMetadata.KEY: MambaGateBatchMetadata(num_decode_tokens, num_prefill_tokens)}` computed by `split_mamba_decodes_and_prefills(self.query_start_loc.cpu[:num_reqs+1], num_computed_tokens_cpu_tensor < num_prompt_tokens_cpu_tensor, optimistic_seq_lens_cpu[:num_reqs], num_tokens)` (`gpu_model_runner.py:2293-2312`). `execute_model` passes `num_tokens=num_tokens_unpadded` and `num_scheduled_tokens=scheduler_output.num_scheduled_tokens` (`:4347, 4355`).
- SSM-side metadata: `BaseMambaAttentionMetadataBuilder._compute_common_metadata` now calls the same `split_mamba_decodes_and_prefills(query_start_loc_cpu, is_prefilling, seq_lens_cpu_upper_bound, num_actual_tokens, decode_threshold)` (`mamba_attn.py:420-438`) with `decode_threshold = 1` when `num_accepted_tokens is None`. The runner builds `is_prefilling = num_computed_tokens_cpu < num_prompt_tokens_cpu`, `seq_lens_cpu_upper_bound = optimistic_seq_lens_cpu[:num_reqs_padded]`, `num_actual_tokens = num_tokens_padded` (`gpu_model_runner.py:2367-2382, 2431-2449`), and `num_tokens_padded`/`num_reqs_padded` are only passed when `pad_attn = cudagraph_mode == CUDAGraphMode.FULL` (`:4286, 4348-4350`), which `--enforce-eager` excludes; otherwise they fall back to the unpadded values (`:2314-2315`). So both roles derive the counts from the same CPU state with the same function.
- `split_mamba_decodes_and_prefills` (`mamba_attn.py:38-62`) replaces the stock `split_decodes_and_prefills(common_attn_metadata, decode_threshold, treat_short_extends_as_decodes=False)` plus the stock builder's "one-token prefills with prior Mamba state become decodes" rewrite of `is_prefilling`. New logic: `single_token_extend = (query_lens == 1) & (seq_lens_cpu > 1)`; `is_prefill = (query_lens > decode_threshold) | (is_prefilling & ~single_token_extend)`; `num_decodes = argmax(is_prefill)`; token counts from `query_start_loc_cpu`. This is the same classification as stock; the only behavioural difference is that stock also wrote the rewritten `is_prefilling` back into `common_attn_metadata` via `.replace(...)`, which the branch does not (nothing after `:438` in the builder reads `is_prefilling`).

## 6. `linear.py` and `mamba_utils.py` changes

`vllm/model_executor/layers/linear.py`:
- `_linear_tp_rank_and_size(disable_tp, tp_group)` (`:50-57`): `(0, 1)` if `disable_tp`; `(tp_group.rank_in_group, tp_group.world_size)` if a group is given; else the global TP rank/size.
- `LinearBase.__init__` takes `tp_group: GroupCoordinator | None = None` (`:270`), stores `self.tp_group = tp_group if not disable_tp else None` and sets `self.tp_rank, self.tp_size` from it (`:294-295`). `ColumnParallelLinear` (`:450-453`), `MergedColumnParallelLinear` (`:642-645`) and `RowParallelLinear` (`:1610-1613`) accept and forward the argument; partition sizes (`output_size_per_partition`, `input_size_per_partition`) derive from the branch size.
- Collectives: `ColumnParallelLinear.forward` with `gather_output` on a custom group does `torch.distributed.all_gather(shards, shard, group=self.tp_group.device_group)` + `torch.cat` (`:577-585`; unused by the mixers, which never gather). `RowParallelLinear.forward` with a custom group does `output = output_parallel.contiguous(); torch.distributed.all_reduce(output, group=self.tp_group.device_group)` instead of `tensor_model_parallel_all_reduce` (`:1716-1720`), so vLLM's custom all-reduce / symmetric-memory paths are bypassed for `x_proj` and `out_proj`.
- Weight loaders are unchanged and already index by `self.tp_rank` (`ColumnParallelLinear.weight_loader` `:547`, `MergedColumnParallelLinear.weight_loader` `:812-815`, `RowParallelLinear.weight_loader` `:1677`), so a `[I, H]` half of `in_proj` is narrowed to rows `[rank*I/G, (rank+1)*I/G)` of the branch rank; `x_proj`'s `[R+2N, I]` is narrowed along the input dim; `out_proj`'s `[H, I]` along the input dim. `QKVParallelLinear` (`:1018`) and the indexer linear (`:1422`) still read the global TP size (irrelevant to Mamba).
- `RowParallelLinear` bias: `bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias` (`:1712`) now uses the branch rank, so `out_proj` bias is added once inside the SSM group.

`vllm/model_executor/layers/mamba/mamba_utils.py`: adds the constant and the two functions quoted in section 3 (`:28-61`); imports `get_mamba_gate_tensor_model_parallel_world_size` and `get_tp_group` from `vllm.distributed` (`:14-18`, re-exported through `vllm/distributed/__init__.py`'s `from .parallel_state import *`). Nothing else in the file changes (state shape calculators are untouched; the `S`-way shapes come from passing `tp_world_size=S`).

Mixer-local loaders: `MambaMixerSSM` defines `weight_loader(param, w): param.data.copy_(w.narrow(0, self.channel_offset, shard_size))` and `A_weight_loader` = `weight_loader(param, -exp(w.float()))` for `A` and `D` (`mamba_mixer_ssm.py:139-155`), replacing the stock split-by-global-TP-rank loader (`mamba_mixer.py:128-138 (main)`).

Model loader (`mamba.py:305-345`): when the split is enabled, `split_weights()` slices every `*.mixer.in_proj.weight|bias` to rows `[I:2I]` (gate) or `[:I]` (SSM) after checking `weight.shape[0] == 2*I`; gate ranks pass `skip_substrs = [".mixer.A", ".mixer.D", ".mixer.conv1d.", ".mixer.x_proj.", ".mixer.dt_proj.", ".mixer.dt_layernorm.", ".mixer.b_layernorm.", ".mixer.c_layernorm."]` plus `".mixer.out_proj."` if `S > 0`; `AutoWeightsLoader` applies `hf_to_vllm_mapper` (`.A_log -> .A`, `mamba.py:212`) before the skip filter (`models/utils.py:416-421 (main)`). SSM ranks skip nothing.

## 7. Model wiring

- `MambaDecoderLayer.__init__` (`mamba.py:67-72`): `mixer_cls = MambaMixer`; if `enable_mamba_sg_tp`, `info = get_mamba_sg_tp_info()`, `RuntimeError` unless `info.enabled and info.role in ("gate", "ssm")`, then `MambaMixerGate` or `MambaMixerSSM` with the same constructor arguments as stock (`:73-89`), `prefix=f"{prefix}.mixer"`.
- `MambaModel.__init__`: validation and vocab padding (section 1). `MambaForCausalLM`: `lm_head` padding (`:230-235`), state shape (`:279-289`), `load_weights` (section 6).
- `vllm/model_executor/models/jamba.py` is not in the diff (0 changed lines) and still imports and instantiates stock `MambaMixer` (`jamba.py:28, 133 (main)`); `plamo2.py` has its own mixer. Hence the split applies to `MambaForCausalLM` only, which covers `mamba` and `falcon_mamba` checkpoints (`is_falcon_mamba`, `mamba.py:64`). Enabling the flag with Jamba would build the branch groups but the model would still run stock `MambaMixer` over the full TP group (not exercised by any test).

## 8. Tests

`tests/config/test_mamba_sg_tp.py` (76 lines):
- `test_defaults`: `ParallelConfig().enable_mamba_sg_tp` is False.
- `test_valid_split` over `(tp, gate, ssm)` in `[(3,1,2), (4,2,2), (6,4,2), (6,2,4), (5,3,2), (2,1,1), (1,1,0)]` (`:16-31`), monkeypatching `current_platform.device_count` to `tp` so `ParallelConfig.__post_init__`'s GPU-count check passes.
- `test_invalid_split`: enable without sizes, sizes without enable, and at tp=4 the pairs `(0,4), (-2,6), (5,-1), (4,0), (2,3), (1,1)` all raise `ValueError` (`:34-54`).
- `test_cli_arguments`: parses `--tensor-parallel-size 4 --enable-mamba-sg-tp --tensor-parallel-size-gate 2 --tensor-parallel-size-ssm 2` into `EngineArgs` (`:57-76`).

`tests/distributed/test_mamba_sg_tp_rank.py` (119 lines), all CPU with monkeypatched module globals:
- `test_logical_split`: `get_mamba_sg_tp_info()` for sizes `None`, `(2,2)` ranks 0-3, `(1,4)` rank 1, `(4,1)` rank 4, `(4,2)` rank 5, `(2,4)` rank 5 (`:18-37`).
- `test_lifecycle_and_conflicting_config`: with fake `_TP` / `_MAMBA_BRANCH_TP` objects, `ensure_model_parallel_initialized(4, 1)` succeeds when `get_current_vllm_config()` returns the 2+2 config and `get_mamba_branch_tp_group()` is the fake branch; a default `ParallelConfig` makes it raise `ValueError` matching `"Mamba"`; `destroy_model_parallel()` resets both globals and calls `destroy()` once on each fake group (`:40-79`).
- `test_signed_product_matches_channels_across_uneven_shards` for `(gate_tp, ssm_tp)` in `[(1,2), (2,2), (4,2), (2,4)]` (`:82-119`): 8 channels x 3 tokens, `gate = [0, -0.0, 2, -3, 4, -2, -5, 0]`, `ssm = [-6, -1, -3, -2, 0, 3, -5, 2]`, `expected = (gate*ssm).bfloat16()`; `torch.distributed.all_reduce` is monkeypatched first to record each rank's packed buffer, then to add all other recorded packets into the caller's buffer; asserts `assert_close(result, reference, rtol=0, atol=0)` and equal `signbit`s for each SSM shard. It checks channel alignment for unequal G/S and the zero / `-0.0` / sign cases. It does not exercise NCCL, the mixers, or the metadata path.

`tests/v1/core/test_kv_cache_utils.py:1874-1893` `test_get_kv_cache_configs_with_cache_free_worker`: specs `[{}, {"mixer": MambaSpec(...)}]`, memory `[0, 10 pages]` -> worker 0 gets `num_blocks=10, [], []`, worker 1 one tensor of 10 pages, and `generate_scheduler_kv_cache_config` returns `num_blocks == 10` with the `["mixer"]` group.

Absent: any GPU/e2e test, any comparison of `MambaMixerGate`+`MambaMixerSSM` against stock `MambaMixer` logits, any test of `split_mamba_decodes_and_prefills` against the stock splitter, any test that the two roles compute equal segment counts.

Running them: `pytest tests/config/test_mamba_sg_tp.py tests/distributed/test_mamba_sg_tp_rank.py tests/v1/core/test_kv_cache_utils.py -k "mamba_sg or signed_product or logical_split or lifecycle or cache_free_worker"` on a checkout of the branch (`tests/conftest.py` must import; vLLM installed). (inference) `test_lifecycle_and_conflicting_config` builds `ParallelConfig(tensor_parallel_size=4, ...)` without patching `device_count`; `ParallelConfig.__post_init__` raises `"World size (4) is larger than the number of available GPUs"` when `current_platform.is_cuda()` and fewer than 4 GPUs are visible (`parallel.py:909-920`), so that test needs a non-CUDA platform or >= 4 GPUs.

## 9. Comparison with the July 2026 design (NOTES.md sections 3, 6) and what this branch costs

What the July code (`2195e2a4b`) did: positional roles with first half gate; `gate == ssm == tp/2` enforced; two extra groups (`mamba_sg_branch`, `mamba_sg_pair`); gate rank computes raw `z [I/k, T]` and `pair.send`s it to its SSM partner; the SSM rank fuses the gate inside the scan kernels (`z=`), does `x_proj` and `out_proj` with 2-rank all-reduces and `pair.broadcast`s the finished `[T, H]`; gate workers own no cache groups and therefore skipped batch reordering (F2 corruption); custom `nn.Linear` loaders.

What this branch does differently:
1. Arbitrary `G` and `S` (section 1-2), one branch group coordinator, no pair group, no P2P.
2. The gate is applied outside the kernels through a log/sign all-reduce over the whole TP group (section 3), after which `out_proj` is reduced inside the SSM group and the result is broadcast from TP rank `G`.
3. Gate workers reorder the batch (threshold 1) and compute the prefill/decode boundary from the same CPU state and the same function as the SSM builder (section 5), removing the F2 failure mode by construction.
4. Standard `*ParallelLinear` classes with a `tp_group` parameter instead of hand-written loaders; weight split done once in `load_weights`.
5. KV-cache plumbing for cache-free workers made explicit (empty group list, `min_num_blocks` over cache owners only, scheduler config from a cache owner).

(inference) The problem being solved is to allow `G != S` ("independent tensor parallelism") without the pairwise P2P that only works for equal sizes: the uncommitted July 1+3 patch had to broadcast every gate shard and zero-pad local widths; here a single SUM collective with absolute channel offsets expresses the elementwise join for any `(G, S)`, and the same change gives gate workers a reorder path that fixes F2.

Costs read from the code:
- Collectives per block (decode step): SSM ranks 4, gate ranks 2 (July: SSM 2 AR + 1 recv + 1 bcast = 4, gate 1 send + 1 bcast = 2; stock TP: 2). Mixed step: 6 / 3.
- Bytes per token: product AR `2*I*4 B` on every rank over `G+S` ranks (Mamba-2.8B, `I=5120`: 40 KB; Falcon-Mamba-7B, `I=8192`: 64 KB), plus `x_proj` AR `(R+2N)*2 B` (384 B for 2.8B) and `out_proj` AR `H*2 B` (5 KB) inside the SSM group, plus broadcast `H*2 B` (5 KB) over all ranks. Stock TP: 384 B + 5 KB per token over 4 ranks. July: P2P `I/k*2 B` (5 KB at k=2) + 2x AR_2 + bcast_2 of 5 KB. The product AR is thus ~8x the stock `out_proj` all-reduce in bytes and ships zeros for every channel the rank does not own (with 2+2 each rank fills half of the fields).
- Replication: none of the mixer weights are replicated across roles. Per-rank weight bytes are unbalanced as in July: at 2+2 on Mamba-2.8B an SSM rank holds `in_proj_x [2560, 2560]` + `out_proj [2560, 2560]` in bf16 = 26.2 MB plus `x_proj`/`dt_proj`/`A`/`D`/conv ~2 MB per layer (~28 MB) versus ~20.7 MB for a stock TP-4 rank and 13.1 MB for a gate rank (NOTES F1 arithmetic applies unchanged). State traffic per SSM rank is `I/S` wide, i.e. twice a TP-4 rank's at 2+2.
- Extra kernels per layer per segment: `.float()`, `.abs()`, `log`, `signbit`+copy, `packed.zero_()` over the whole `[T, 2, I]`, and on SSM ranks `exp`, `where`, `.to(dtype)`, two transposes / `.contiguous()`; one `torch.empty((T,2,I), fp32)` per `execute_model` (cached allocator); raw `torch.distributed` collectives (no custom all-reduce) for every collective on this path.
- Operational constraints: `--enforce-eager` only (no CUDA graphs), no speculative decoding, no ubatching, V1 runner only (`mamba.py:129-138`).

## 10. Risks and bugs visible in the code

1. **No cross-role check of segment sizes.** The product AR requires both roles to call `mamba_split_all_reduce_product` with identical `T` per segment and in the same order. The counts come from independent computations on each worker (`gpu_model_runner.py:2293-2312` vs `mamba_attn.py:420-438`) using the same CPU tensors; any divergence (different `optimistic_seq_lens_cpu`, a worker that skipped a reorder, padding on one side) would produce an NCCL size mismatch with no assertion. Padded `num_actual_tokens` only occurs with FULL CUDA graphs, which the config rejects.
2. **Hard assert on an unexpected path.** `MambaMixerGate.forward_impl` with batch metadata present but no workspace raises `AssertionError("Mamba gate-only output projection is missing")` when `S > 0` (`mamba_mixer_gate.py:160`). Metadata without a workspace is only produced by `_dummy_run(force_attention=True)` (`gpu_model_runner.py:5973, 6845`), i.e. FULL-cudagraph warmup, which `--enforce-eager` excludes; the coupling is implicit.
3. **NaN on overflow.** `log|v| = +inf` for an infinite factor combined with a zero partner (`-inf`) gives `NaN` after the SUM (`mamba_utils.py:45-53`); there is no clamp. Finite values are safe; sign bits are exact.
4. **`ensure_model_parallel_initialized` re-entry** compares `_mamba_sg_tp_sizes(get_current_vllm_config().parallel_config)` with the initialised sizes (`parallel_state.py:2047-2051`). `get_current_vllm_config()` returns a default config outside a `set_current_vllm_config` context, which would make a second call raise even though nothing changed. In the tree there is a single caller (`gpu_worker.py:1359 (main)`), so this is dormant.
5. **Redundant broadcast.** `broadcast_mamba_split_output` sends `[T, H]` from TP rank `G` to every TP rank, including the other `S-1` SSM ranks that already hold the identical reduced output (`mamba_utils.py:56-61`, `mamba_mixer_ssm.py:473-477`).
6. **Full-width fp32 workspace.** The AR payload is `[T, 2, I]` fp32 for every rank irrespective of its shard width; `packed.zero_()` rewrites it per call. This is the alternative the Nov-1 design doc dismissed as "ships zeros", made larger by the second field and fp32.
7. **Gate-only mode changes the model.** `G=1, S=0` ("gate-only experiment", `parallel.py:459-463`) makes every mixer compute `out_proj(silu(in_proj_z(h)))` (`mamba_mixer_gate.py:160-171`), dropping the SSM path entirely; `out_proj` is loaded on the gate rank in that mode (`mamba.py:342-343`). Nothing documents what it is for.
8. **Test gaps.** No test compares the split against stock `MambaMixer`; the all-reduce is emulated in Python; no test of the gate/SSM metadata agreement; `test_lifecycle_and_conflicting_config` (inference) fails on CUDA hosts with fewer than 4 GPUs because of `ParallelConfig.__post_init__` (`parallel.py:909-920`).
9. **Bypassed communicators.** All new collectives use `torch.distributed` on `device_group` directly (`mamba_utils.py:47`, `linear.py:582, 1720`, `GroupCoordinator.broadcast` `parallel_state.py:755-757`), and the branch group has no device communicator (`parallel_state.py:1874`), so vLLM's custom all-reduce, pynccl and symmetric-memory optimisations are not used on this path.
10. **Jamba not covered.** Enabling the flag for a Jamba checkpoint would still build `MambaMixer` over the full TP group (`jamba.py` untouched); no guard rejects that combination.
11. Minor: `MambaMixerSSM.forward_impl` adds an early `return` for `num_actual_tokens == 0` before any collective (`:314-315`), mirrored in the gate (`:127-128`); the vocab padding `lcm(64, TP)` changes padded-vocab shard sizes for non-power-of-two TP (`mamba.py:139`).

## Open questions

- Was `G != S` ever run end to end (e.g. 1+3 or 3+1), and against which model? No artefact in the tree records a run; the config test accepts (3,1,2), (6,4,2), (5,3,2).
- Why a SUM all-reduce of `2*I` fp32 fields rather than an all-gather of the `I` bf16 channel slices (what the Nov-1 design doc chose) or a gate->SSM point-to-point of `silu(z)` slices? The commit message and code carry no rationale.
- Is the per-step `torch.empty` workspace intended to become a persistent buffer, and is the gate-side `float()` + `log` cost acceptable at prefill sizes?
- Has the equivalence of `split_mamba_decodes_and_prefills` with the stock Mamba1 splitter been validated on chunked-prefill and single-token-extend batches on real traffic (the F2 scenario: `max_num_seqs` 8, waves of finishing requests)?
- What is the "gate-only experiment" (`G=1, S=0`) measuring?
- Why does the SSM leader broadcast to the whole TP group instead of only to gate ranks (a `G+1`-rank group would suffice)?
- Does the 2+2 design beat stock TP-4 anywhere given 4 sequential collectives and an 8x larger cross-role payload per block? No measurements are in the branch.
