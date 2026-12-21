# Design: extending the SSM/gate split to Mamba-2 (Nemotron 3 Nano) and GDN (Qwen3.5-35B-A3B)

Implementation design for a developer, 2026-12-21. Read-only analysis of:

- **Base** `sg-hybrid:` = fork branch `mmp/sg-hybrid` (commit `bb2a9c1fb0`, the collaborator's working tree of 2026-12-21, 16 files changed on top of `55ce7fb`).
- **Stock** `stock:` = worktree `/tmp/pace-vllm-hazem` (commit `55ce7fb`); every file cited as `stock:` is byte-identical on `sg-hybrid` (checked with `git diff --quiet 55ce7fbc3c bb2a9c1fb0 -- <path>` for `mamba_mixer2.py`, `mamba_utils.py`, `nemotron_h.py`, `mamba2_attn.py`, `gdn_attn.py`, `gdn/*.py`, `qwen3_next.py`, `qwen3_5.py`, `platforms/interface.py`, `kernel_warmup.py`). The only stock file in this report that the WIP did touch is `v1/attention/backends/mamba_attn.py` (two `.contiguous()` fixes, `sg-hybrid:475-480, 669-674`).
- Background used: `handover/hazem/analysis/pass2_agent4_jamba_gdn.md` (DP-M1..M10, DP-G1..G12), `docs/hazem_code_map.md` 1.2-1.4, 1.7, 2, `handover/hazem/wip-2026-12-21/README.md`, `docs/sg_keep_change_contribute.md`.

Citations are `file:line` with a branch prefix. Statements marked **(inference)** go beyond what the code says. Design constraints (decided with the user, including the 2026-12-21 update):

| constraint | consequence in this document |
|---|---|
| equal roles only: 1+1 (TP 2), 2+2 (TP 4), 4+4 (TP 8); 4+4 cannot be tested on the 4-GPU host | role size `R = TP/2` everywhere; the uneven all-to-all branch and the fp32 uneven `out_proj` path of the WIP (`sg-hybrid:mamba_sg.py:208-229`) are **out of scope** for the new mixers (left untouched for Mamba-1); 4+4 is admitted purely by the head/group divisibility rules of section 1.3 and exercised only by CPU unit tests |
| rotation as in the WIP (by gate set per mixer) | `rotation = mixer_index * gate_size` (`sg-hybrid:mamba_sg.py:87-89`) reused unchanged; the mixer index counts only the layers of the mixer family (Jamba precedent `sg-hybrid:jamba.py:361-368`) |
| keep the WIP pair-group PRODUCT all-reduce as the join | `MambaSGExchange.project` (`sg-hybrid:mamba_sg.py:189-238`) is generalised, not replaced; a pair all-gather variant is listed as a risk mitigation only (section 8, R1) |
| Nemotron first, then Qwen3.5 | sections 2-3 before 4-5; checklist order in section 9 |
| Qwen3.5 v1: sequence-parallel MoE off, MTP off | hard fences in `config/vllm.py` (section 5.4); no spec-aware metadata design |
| bf16 end to end (weights, activations, exchange, reductions); no fp32 validation paths, no mixed-precision tricks | validation = bf16 SG vs bf16 stock TP with tolerances calibrated by a TP-vs-TP repeat (section 7); the WIP's fp32-only test fixtures are not reused for the new mixers |
| quantization acceptable (e.g. FP8 Qwen3.5) | all split projections are `LinearBase` subclasses constructed with the model's `quant_config` and the stock prefixes, so `quant_method.apply` and the v2 weight loaders are used; `--sg-custom-projections` (`SGProjectionMethod`, `sg-hybrid:mamba_sg.py:31-73`) is refused for the new families (section 1.6) |
| kernel fusions out of scope | the join stays a separate NCCL op; no fused gate-in-kernel paths |
| new files where possible | package `vllm/model_executor/layers/mamba/sg/` holds the core and the adapters; stock files get small default-preserving hooks listed in section 1.7 |

---

## 0. Executive summary

1. The WIP's exchange is already mixer-agnostic in its mechanics: `MambaSGExchange.__init__` only needs a channel count `U` and a rotation (`sg-hybrid:mamba_sg.py:96-129`), `project()` only needs a `[T_pad, U/R]` local tensor, an output buffer and a role-sharded `RowParallelLinear` (`:189-238`). What is Mamba-1-specific is (a) the half-selector loader `MambaSGInputProjection` (`:241-264`), (b) the channel unit (1 channel) and (c) the places in `mamba_mixer.py` that call it. The design keeps `MambaSGExchange` as the base class and adds `SGExchange(MambaSGExchange)` in a new package with a `ShardMap` (unit = channel | head | value head with GVA co-location), quant-aware projection factories, a packed-row window loader and one new splitting custom op `vllm::sg_join_project` used by every family.
2. **Mamba-2** (`MambaMixer2`): cut between `torch.ops.vllm.mamba_mixer2` (`stock:mamba_mixer2.py:553-557`) and the `gate = projected_states[..., :tped_intermediate_size]` read (`:563`). SSM ranks load chunks 1-4 of the packed `in_proj` (`x | B | C | dt`, rows `[I, 2I+2GN+nH)`), gate ranks chunk 0 (`z`, rows `[0, I)`); both roles hold the `norm.weight` slice and an `out_proj` shard. Join = pair PRODUCT of `y` (SSM) and `silu(z)` (gate), **then** the grouped RMSNorm on each role's shard (local because `n_groups % R == 0`; `G == 1` is refused), then `out_proj` + role SUM. Stock scan/conv/state code is untouched; the SSM role differs from stock only by `tp_size/tp_rank = (R, role_rank)` and a `z_offset = 0`.
3. **GDN** (`QwenGatedDeltaNetAttention`): cut between `torch.ops.vllm.qwen_gdn_attention_core` (`stock:qwen_gdn_linear_attn.py:954-960`) and `_output_projection` (`:965`, `:852-869`). SSM ranks hold `q, k, v` of `in_proj_qkvz`, `in_proj_ba`, `conv1d`, `A_log`, `dt_bias`, `norm.weight` (128 elements, replicated) and both states; gate ranks hold the `z` rows (Qwen3.5 checkpoint tensor `in_proj_z`, stacked shard 3 of `in_proj_qkvz`, `stock:qwen3_5.py:212-219`) and an `out_proj` shard. Join = per-head RMSNorm **on the SSM rank first** (`norm_before_gate=True`, `:537-544`), then pair PRODUCT with `silu(z)`, then `out_proj` + role SUM. The stock recurrence op is reused as is because every `self.tp_size` inside it becomes the role size.
4. Role admission is a head constraint: Mamba-2 needs `mamba_num_heads % R == 0 and n_groups % R == 0` (`stock:mamba_mixer2.py:285-292`), GDN needs `linear_num_value_heads % R == 0 and linear_num_key_heads % R == 0` (`stock:qwen_gdn_linear_attn.py:517-528, 655, 1432`; GVA mapping `v-head -> k-head = i // (V/K)`). Nemotron (64 heads, 8 groups) and Qwen3.5 (32 v-heads, 16 k-heads) admit 1+1, 2+2 and 4+4.
5. The runner/scheduler plumbing the WIP added is already numerically right for both new families (threshold 1 and `UNIFORM_BATCH` are shared by `BaseMambaAttentionMetadataBuilder` `stock:mamba_attn.py:81-82` and `GDNAttentionMetadataBuilder` `stock:gdn_attn.py:83-85`); only the hard-coded Mamba-1 class names in `sg-hybrid:gpu_model_runner.py:7040, 7102` must be keyed on the family. `_merge_rotated_mamba_groups` (`sg-hybrid:kv_cache_utils.py:2051-2080`) needs no change and gives Nemotron 3 cache groups instead of 5 and Qwen3.5 3 instead of 4 under rotation.
6. Scheduler-side state shapes must use the SSM role size in `stock:nemotron_h.py:863` and `stock:qwen3_5.py:538` (and `stock:qwen3_next.py:859`) exactly as `sg-hybrid:jamba.py:634-635` does; the page-size planner (`stock:platforms/interface.py:853-862`) then follows automatically.
7. Estimated effort: Nemotron end to end about 9-11 developer days (core 3, Mamba-2 adapter 2-3, wiring + tests 3, graphs/validation 1-2), Qwen3.5 a further 5-7 days on top of the shared core.

---

## 1. The mixer-agnostic core

### 1.1 Module layout

```
vllm/model_executor/layers/mamba/sg/
  __init__.py      re-exports: SGExchange, ShardMap, sg_family_for, make_mamba2_mixer, make_gdn_mixer
  registry.py      SGFamily descriptors (architecture -> backend enum, mixer-layer indices, ShardMap, admission checks)
  shards.py        ShardMap; role-aware sharded_weight_loader; RowWindow (packed-checkpoint row narrowing incl. FP8 block scales)
  core.py          SGExchange(MambaSGExchange): join / role_reduce / tail; projection factories; SGGateMixerBase;
                   the custom op vllm::sg_join_project
  mamba2.py        MambaMixer2SG (SSM role), MambaMixer2Gate, SGGroupedRMSNorm, make_mamba2_mixer()
  gdn.py           QwenGDNAttentionSG (SSM role), QwenGDNGate, make_gdn_mixer()
  mamba1.py        phase B only: new home of MambaMixerGate / MambaMixerSSM (today thin re-exports of the WIP classes)
```

Why a subclass of the WIP class and not a move: the collaborator still edits `mamba_sg.py`, `mamba_mixer.py`, `mamba_mixer_gate.py` (his Dec 19-21 diff touched all three). Until his branch is merged, **phase A** adds `sg/` next to his files and imports from them; nothing in his three files changes. **Phase B** (after reconciliation) moves the functions listed in 1.8 into `sg/core.py` and leaves `mamba_sg.py` as a re-export shim. The adapters are written against the `SGExchange` API from day one, so phase B does not touch them.

Justified alternative considered and rejected: one monolithic `mamba_sg.py` extension (fastest to write, but every Mamba-2/GDN change would collide with his edits to the same file).

### 1.2 Role geometry and rotation (kept from the WIP, stated precisely)

All of this is `sg-hybrid:parallel_state.py` and `sg-hybrid:mamba_sg.py`; nothing changes.

- Sizes: `gate_size = ssm_size = R = TP/2` (`ParallelConfig` fields `sg-hybrid:config/parallel.py:131-134`; sum check `:465-470`). New check (section 1.7, H8): `gate_size == ssm_size`, i.e. equal roles only.
- Rotation of mixer `m`: `rotation = m * gate_size` if `sg_rotate_roles` else 0 (`sg-hybrid:mamba_sg.py:89`), reduced mod TP (`:108`). For equal roles rotation takes the two values `{0, R}`.
- Membership: `mamba_branch_ranks(ranks, gate_size, rotation)` rotates the rank list and takes the first `gate_size` as gate, rest as SSM, both sorted (`sg-hybrid:parallel_state.py:1392-1398`). For equal roles: mixer `m` even -> gate `{0..R-1}`, SSM `{R..2R-1}`; `m` odd -> swapped. Logical role rank of physical rank `r` is `r mod R` in both cases (`sg-hybrid:mamba_sg.py:113-114`).
- Partner: physical rank `r` always pairs with `(r + R) mod TP`; the pair groups are `[ranks[i], ranks[i+R]]` (`sg-hybrid:parallel_state.py:1872-1884`). The pair holds the **same logical shard** of the gated axis (`left.tp_rank == right.tp_rank`, asserted by the WIP test `sg-hybrid:test_mamba_sg_parallel.py:73-76`), which is what makes a PRODUCT all-reduce a valid join.
- Branch groups: for balanced roles only rotation 0 is built (`:1852-1858`) and `get_mamba_branch_group()` returns it for any rotation (`:1378-1382`); correct because swapping roles does not change the two rank sets. At TP 2 no branch groups exist (`:1849`), `get_mamba_pair_group()` returns the TP group (`:1385-1387`), and `branch_group is None` (`sg-hybrid:mamba_sg.py:115-117`), so 1+1 performs one PRODUCT and no SUM.
- Exchange group for equal roles: the pair group (`sg-hybrid:mamba_sg.py:118-119`).
- Per-layer balance: with rotation each rank is SSM in `ceil/floor(L_mixer/2)` of the family's layers (Nemotron 23 Mamba-2 layers: 11 or 12 per rank; Qwen3.5 30 GDN layers: 15).
- 4+4 at TP 8: pairs `(0,4),(1,5),(2,6),(3,7)`, branch groups `{0,1,2,3}/{4,5,6,7}`, role rank `r mod 4`. Nothing in the geometry code is TP-4-specific; the WIP CPU test already parametrises `(8, 2)` (`sg-hybrid:test_mamba_sg_parallel.py:21-23`) and gets an `(8, 4)` case in section 7.1.

### 1.3 `ShardMap`: the gated axis and its admissible shards (new, `sg/shards.py`)

The exchange operates on one axis, the **gated axis** of width `U`: the channels that are multiplied by `silu(z)`. The only thing the core must know per family is how that axis may be cut.

```python
@dataclass(frozen=True)
class ShardMap:
    total: int        # U
    unit: int = 1     # smallest movable block in channels
    bundle: int = 1   # number of units that must stay on one rank

    def admits(self, role: int) -> bool:
        return self.total % role == 0 and (self.total // role) % (self.unit * self.bundle) == 0
    def width(self, role: int) -> int:      # channels per role rank
        return self.total // role
    def slice(self, role: int, rank: int) -> slice:
        w = self.width(role); return slice(rank * w, (rank + 1) * w)
```

| family | `total` | `unit` | `bundle` | `admits(R)` reduces to | source of the rule |
|---|---|---|---|---|---|
| Mamba-1 | `intermediate_size` | 1 | 1 | `I % R == 0` | `sg-hybrid:config/model.py:1245-1249` |
| Mamba-2 | `I = num_heads * head_dim` | `head_dim` | `num_heads // n_groups` (heads per group) | `num_heads % R == 0 and n_groups % R == 0` | `stock:mamba_mixer2.py:285-292` (heads), `:289-292` + `Mixer2RMSNormGated` group statistic `:128-139` (groups must stay whole so the norm needs no collective) |
| GDN | `value_dim = num_v_heads * head_v_dim` | `head_v_dim` | `num_v_heads // num_k_heads` (v-heads per k-head, GVA) | `num_v_heads % R == 0 and num_k_heads % R == 0` | `stock:qwen_gdn_linear_attn.py:520-523` (A_log by v-heads), `:655, 1432` (k-heads), `fla/ops/fused_recurrent.py` maps v-head `i` to k-head `i // (V/K)` (agent 4, C.4) |

Derivation of the Mamba-2 row: `(I/R) % (hd * nH/G) == 0` <=> `(nH/R) % (nH/G) == 0` <=> `G % R == 0` given `nH % R == 0`. For GDN: `(V/R) % (V/K) == 0` <=> `K % R == 0`. Both are exactly the stock TP constraints with `R` in place of `TP`, which is why the stock loaders can be reused with role `tp_size/tp_rank`.

`ShardMap` governs only the gated axis and role admission. The **side shards** of the SSM role (B/C groups and dt heads for Mamba-2; q/k key heads, `b/a` heads and the conv over `[q|k|v]` for GDN) are produced by the stock sharding code once it is given `tp_size = R, tp_rank = role_rank` (section 2.2, 4.2); they are consistent with the gated-axis slice because both are head-major with the same head order.

Concrete widths per role rank:

| model | layout | gated-axis width `U/R` | Mamba-2 heads / groups per SSM rank | GDN v-heads / k-heads per SSM rank |
|---|---|---|---|---|
| Nemotron 3 Nano (`I` 4096, 64 heads x 64, `G` 8) | 1+1 | 4096 | 64 / 8 | - |
| | 2+2 | 2048 | 32 / 4 | - |
| | 4+4 | 1024 | 16 / 2 | - |
| Qwen3.5-35B-A3B (`V` 32 x 128, `K` 16 x 128) | 1+1 | 4096 | - | 32 / 16 |
| | 2+2 | 2048 | - | 16 / 8 |
| | 4+4 | 1024 | - | 8 / 4 |

### 1.4 Exchange / join API (`sg/core.py`)

```python
class SGExchange(MambaSGExchange):                      # sg-hybrid:mamba_sg.py:76 is the base
    @classmethod
    def for_mixer(cls, parallel_config, shard_map: ShardMap, mixer_index: int) -> "SGExchange | None"
        # None when SG is off; otherwise rotation = mixer_index * gate_size (same rule as the WIP)
    def __init__(self, shard_map, *, rotation): super().__init__(shard_map.total, rotation=rotation)
        # asserts: gate_size == ssm_size (equal roles), shard_map.admits(self.tp_size)
    # role geometry inherited: is_gate, tp_size (=R), tp_rank (=role rank), branch_group, exchange_group (pair)

    def join(self, local: torch.Tensor) -> torch.Tensor:
        """Pair PRODUCT all-reduce of [T_pad, U/R]; both ranks of the pair return y * silu(z)."""
        return self._reduce(self.exchange_group, local.contiguous(), torch.distributed.ReduceOp.PRODUCT)
    def role_reduce(self, partial: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """SUM all-reduce of [T_pad, H] inside the role group (no-op at R == 1)."""
    def tail(self, local, output, out_proj, *, post_join=None) -> None:
        """join -> (post_join) -> out_proj -> role_reduce(out=output) -> + bias. Generalises project()."""
```

`join`/`role_reduce` wrap the WIP's `_reduce` (`sg-hybrid:mamba_sg.py:131-147`: pynccl `comm.all_reduce(value, out_tensor, op)` when the group has a device communicator, else `torch.distributed.all_reduce`). `tail` is `project()` (`:189-238`) minus the uneven branches (`:208-218`, `:220-229`) plus a `post_join` hook (the Mamba-2 grouped norm, section 2.4). Padding (`:196-199`) is kept but is a no-op for the new mixers because their `[T_pad, U/R]` buffers are allocated at the padded token count (section 2.5).

Bytes per token for the join: `2 * U/R` each direction (bf16). Nemotron and Qwen3.5 both have `U = 4096`: 8 KiB (1+1), 4 KiB (2+2), 2 KiB (4+4). Role SUM: `2H` = 5,376 B (Nemotron) / 4,096 B (Qwen3.5), only at `R > 1`.

**One custom op for all families.** `project()` runs inside the Mamba-1 `mamba_mixer` op, which is a splitting op (`stock:compilation.py:751`), so its collectives are invisible to Dynamo and run eagerly between graph pieces in PIECEWISE mode and are captured in FULL mode. The new families keep their stock recurrence ops (`mamba_mixer2`, `qwen_gdn_attention_core`, both splitting ops `stock:compilation.py:750, 755`) and need a second op for the join:

```python
def sg_join_project(local: torch.Tensor, output: torch.Tensor, layer_name: LayerNameType) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer.sg_tail(local, output)            # adapters implement sg_tail via SGExchange.tail
direct_register_custom_op(op_name="sg_join_project", op_func=..., mutates_args=["output"], fake_impl=noop)
```

and `"vllm::sg_join_project"` is appended to `CompilationConfig._attention_ops` (`stock:compilation.py:747-760`) so that it is a splitting op like `mamba_mixer`. Reason to make it a splitting op rather than letting it sit inside a compiled piece: `GroupCoordinator.all_reduce` only exposes SUM through `torch.ops.vllm.all_reduce` (`stock:parallel_state.py:130-139, 641-663`); a PRODUCT reduction has no compile-safe custom op, and the WIP's pynccl calls have only been exercised eagerly or under FULL graphs. Cost: one additional graph piece per mixer layer in PIECEWISE mode (the piece between the recurrence op and the join op is empty on the SSM rank and holds only `silu` on the gate rank).

Alternative (not recommended for v1, listed for completeness): fold `in_proj` + recurrence + join into one op per family, mirroring Mamba-1 exactly. It drops the extra piece but moves the quantised `in_proj` GEMM out of the compiled region and duplicates the stock recurrence call sites.

### 1.5 `out_proj` and the role reduce

Kept from the WIP (`sg-hybrid:mamba_sg.py:170-187`): `RowParallelLinear(U, H, bias, skip_bias_add=True, input_is_parallel=True, reduce_results=False, tp_size=R, tp_rank=role_rank, prefix=f"{prefix}.out_proj")`, **plus** `quant_config=quant_config` (missing in the WIP factory; section 1.6). Both roles hold a `[H, U/R]` shard; each role group's `R` shards tile `[0, U)`, so each group's SUM yields the full block output without a broadcast (code map 1.3). Bias is added once after the reduce (`:235-236`). `RowParallelLinear.forward` applies the bias only on `tp_rank == 0` unless `skip_bias_add` (`stock:linear.py:1737`); `skip_bias_add=True` keeps the WIP semantics.

### 1.6 Projection factories and quantization compatibility

New in `sg/core.py`, replacing the WIP's `make_in_proj`/`make_out_proj` for the new families:

```python
def make_column_proj(self, input_size, output_sizes: list[int], *, bias, quant_config, prefix,
                     row_window: RowWindow | None = None, shard_remap: dict | None = None) -> MergedColumnParallelLinear
def make_row_proj(self, input_size, output_size, *, bias, quant_config, prefix) -> RowParallelLinear
```

Requirements they satisfy:

1. **Quantised linears work unchanged.** Both return stock `LinearBase` subclasses with `quant_config` and the stock `prefix`, so `quant_config.get_quant_method(layer, prefix)` picks the same method as under TP (FP8 example `stock:fp8.py:175-196`, keyed on the prefix and `packed_modules_mapping`), weights are created by `quant_method.create_weights` (`stock:linear.py:482-494, 1659-1671`) and applied by `quant_method.apply` (`:576, 1738`). Per-layer `tp_size/tp_rank` overrides reach quantised parameters through `LinearBase.update_param_tp_status()` (`stock:linear.py:291-295, 509, 1689`), which overwrites the global values `BasevLLMParameter` picks up at construction (`stock:parameter.py:65-66`); the v2 loaders then shard with `self.tp_rank` (`stock:parameter.py:148-154, 156-176, 220-230`). This is the existing mechanism the WIP relies on for Mamba-1 (code map 1.3).
2. **`RowWindow`** (`sg/shards.py`): a `(offset, length)` row window applied to a checkpoint tensor before the stock loader runs, generalising `MambaSGInputProjection._branch_weight` (`sg-hybrid:mamba_sg.py:250-254`) from "half" to "arbitrary row range of a packed tensor". It wraps `weight_loader` and `weight_loader_v2` of the returned layer. Rules: 2-D weights and 1-D biases are narrowed along dim 0 by `(offset, length)`; `BlockQuantScaleParameter` (FP8 block scales, `weight_scale_inv [rows/block_n, cols/block_k]`) is narrowed by `(offset/block_n, length/block_n)` and requires `offset % block_n == 0` (true for Nemotron: offsets `0` and `I = 4096` with `block_n = 128`); `PerTensorScaleParameter` (scalar) is passed through; the window is applied only when `loaded_weight.shape[0]` equals the packed total (the WIP's guard `:251`), so re-loads of already-narrowed tensors are safe.
3. **`shard_remap`**: for stacked checkpoints whose shard ids are global (Qwen3.5 `in_proj_z -> (in_proj_qkvz, 3)`, `stock:qwen3_5.py:214-218`), the gate-role projection has `output_sizes = [V]` and must accept shard id 3 as its shard 0; the wrapper maps `loaded_shard_id` before delegating to `MergedColumnParallelLinear.weight_loader(_v2)` (`stock:linear.py:688-693, 873-878`), which validates ids against `len(output_sizes)` (`:661-686`). Tuple ids `(0,1,2)` on the SSM role's `[K, K, V]` projection are already valid and take the fused path (`:701-769`, `:880-916`).
4. **`--sg-custom-projections` is refused** when the family is not Mamba-1 (`SGProjectionMethod` replaces `quant_method` with an unquantised Triton kernel and packs fp32 weights, `sg-hybrid:mamba_sg.py:31-73, 166-167, 185-186`; incompatible with the bf16-only and quantisation requirements). Check in `config/vllm.py` next to the existing fence (section 1.7, H9).
5. **Role-aware `sharded_weight_loader`.** The stock helper reads the global TP rank (`stock:weight_utils.py:1257-1269`). `sg/shards.py` provides `role_sharded_weight_loader(shard_axis, tp_rank)` (same body with an explicit rank) and `role_composed_loader` for `A = -exp(A_log)` (`stock:mamba_mixer2.py:460-463` uses `composed_weight_loader`). Used for `A, D, dt_bias, norm.weight` (Mamba-2) and `A_log, dt_bias` (GDN). The Mamba-1 WIP does the same inline via `self.conv1d.tp_rank` (`sg-hybrid:mamba_mixer.py:142-149`).

### 1.7 Small stock hooks (all default-preserving, all optional kwargs)

| id | file:line (stock) | change | why |
|---|---|---|---|
| H1 | `compilation.py:747-760` | append `"vllm::sg_join_project"` to `_attention_ops` | the join op must be a splitting op (1.4) |
| H2 | `mamba_mixer2.py:247-265, 282-283` | `MambaMixer2.__init__(..., tp_size: int \| None = None, tp_rank: int \| None = None)`; `self.tp_size = tp_size or get_tensor_model_parallel_world_size()`, same for rank | lets the SSM adapter run the stock constructor with role values |
| H3 | `mamba_mixer2.py:315-340, 345-359, 466-473, 475-477` | pass `tp_size=self.tp_size, tp_rank=self.tp_rank` to `conv1d`, `in_proj`, `out_proj`; build `in_proj`, `out_proj`, `norm` through three one-line factory methods `_make_in_proj()`, `_make_out_proj()`, `_make_norm()` | the adapter overrides the factories instead of copying 280 lines of constructor |
| H4 | `mamba_mixer2.py:459-464` | `sharded_weight_loader(0)` -> role-aware loader with `self.tp_rank` for `A, D, dt_bias` | role shard of head-indexed parameters |
| H5 | `mamba_mixer2.py:675` | `projected_states[..., self.z_offset:]` with `self.z_offset = self.tped_intermediate_size` set at `:513-515` | SSM role projections carry no `z` chunk (`z_offset = 0`) |
| H6 | `mamba_mixer2.py:1057-1067` | `tp_world_size=self.tp_size` instead of `get_tensor_model_parallel_world_size()` at `:1060` | worker-side state shape must be the role shape; also the semantically right value |
| H7 | `gdn/base.py:25-34` and `qwen_gdn_linear_attn.py:434-442, 467-473, 546-554, 527-528` | `GatedDeltaNetAttention.__init__(..., tp_size=None, tp_rank=None)`; pass `tp_size=self.tp_size, tp_rank=self.tp_rank` to `conv1d` and `out_proj`; `create_qkvz_proj`/`create_ba_proj` (already factory methods `:568-616`) take and pass the same; `A_log`/`dt_bias` loaders role-aware | same purpose as H2-H4; `get_state_shape` (`:421-432`), `split_ba` (`:636-644`), `fix_query_key_value_ordering` (`:646-695`), `prepare_gdn_attention_core_inputs` (`:697-808`), `_forward_core` (`:1258-1575`) already read `self.tp_size` |
| H8 | `config/parallel.py:451-475` | add `if gate_size != ssm_size: raise ValueError("... equal role sizes only ...")` | user constraint |
| H9 | `config/vllm.py:934-942` | extend the fence: refuse `parallel_config.use_sequence_parallel_moe` (`stock:config/parallel.py:672-684`) and refuse `sg_custom_projections` unless the family is Mamba-1 | SP-MoE replaces the mixer's TP all-reduce by a reduce-scatter (`stock:qwen3_next.py:535-543`) and chunks the residual (section 4.6); custom projections are unquantised fp32 kernels |
| H10 | `config/model.py:1218-1249` | allow-list and divisibility through `sg_family_for(self)` (section 3.5, 5.5) | per-family head constraints |
| H11 | `gpu_model_runner.py:7037-7040, 7099-7103` (sg-hybrid) | family-keyed backend/builder classes (section 6.1) | names only; values unchanged |

Hooks H2-H7 can be avoided entirely by re-implementing the two constructors inside the adapters (about 150 + 110 lines copied). The hooks are recommended because they are default-preserving one-liners and keep the adapters at the "override three factories and two methods" size.

### 1.8 What WIP code moves where (phase B) and what stays untouched

| WIP symbol (`sg-hybrid:`) | phase A | phase B |
|---|---|---|
| `MambaSGExchange.for_mixer` `mamba_sg.py:79-94` | unchanged (Mamba-1); `SGExchange.for_mixer` adds the `ShardMap` argument | moves to `sg/core.py`; `mamba_sg.py` re-exports |
| `MambaSGExchange.__init__` `:96-129` | unchanged, inherited | moves; `split_sizes` (`:121-129`) stays only for the Mamba-1 uneven path |
| `MambaSGExchange._reduce`, `reduce` `:131-152` | unchanged, inherited (`reduce` = the Mamba-1 `x_proj` reduce, unused by the new families) | moves |
| `MambaSGExchange.make_in_proj/make_out_proj` `:154-187` | unchanged for Mamba-1; new factories in `sg/core.py` | the WIP factories become wrappers around the new ones |
| `MambaSGExchange.project` `:189-238` | unchanged for Mamba-1; `SGExchange.tail` is the equal-roles subset plus `post_join` | `project` calls `tail` for even roles |
| `MambaSGInputProjection` `:241-264` | unchanged for Mamba-1; `RowWindow` in `sg/shards.py` generalises `_branch_weight` | `MambaSGInputProjection = make_column_proj(..., row_window=...)` |
| `SGProjectionMethod` `:31-73`, `ops/sg_projection.py` | untouched (Mamba-1 only; refused for new families) | untouched |
| `MambaMixerGate` `mamba_mixer_gate.py`, `MambaMixerSSM` `mamba_mixer_ssm.py`, `MambaMixer` changes `mamba_mixer.py` | untouched | optionally re-homed under `sg/mamba1.py` |
| `parallel_state.py` groups and helpers `:1374-1398, 1849-1884, 2114-2174` | untouched | untouched |
| flags `config/parallel.py:124-134`, `arg_utils.py:474-476, 1020-1027, 2118-2120` | untouched (plus H8) | untouched |
| `kv_cache_utils._merge_rotated_mamba_groups` `:2051-2080`, call `:2146-2149` | untouched (section 6.3) | untouched |
| `mamba_attn.py` `.contiguous()` fixes `:475-480, 669-674` | untouched (the Mamba-2 builder inherits them: `Mamba2AttentionMetadataBuilder` subclasses the base, `stock:mamba2_attn.py:114-116`) | untouched |

### 1.9 `SGFamily` registry (`sg/registry.py`)

```python
@dataclass(frozen=True)
class SGFamily:
    name: str                                   # "mamba1" | "mamba2" | "gdn"
    architectures: tuple[str, ...]
    backend: MambaAttentionBackendEnum          # MAMBA1 | MAMBA2 | GDN_ATTN (stock:registry.py:176-180)
    shard_map: Callable[[PretrainedConfig], ShardMap]
    mixer_layers: Callable[[PretrainedConfig], list[int]]   # decoder-layer indices carrying the mixer, in model order
    extra_checks: Callable[[PretrainedConfig, ParallelConfig], None]
def sg_family_for(model_config) -> SGFamily | None   # by model_config.architectures[0]; None if not SG-capable
```

Consumers: `ModelConfig.verify_with_parallel_config` (H10), the runner pins (H11), the model files (mixer index = position in `mixer_layers`), tests. Entries: `mamba1` (`MambaForCausalLM`, `FalconMambaForCausalLM`, `JambaForCausalLM`, existing rules), `mamba2` (`NemotronHForCausalLM`; section 3.5), `gdn` (`Qwen3_5MoeForConditionalGeneration`, optionally `Qwen3_5ForConditionalGeneration`; section 5.5). `Qwen3NextForCausalLM` is deliberately not listed (interleaved `qkvz`, DP-G2; see section 8, R7).


---

## 2. Mamba-2 adapter for `MambaMixer2` (`sg/mamba2.py`)

Stock reference points (`stock:mamba_mixer2.py`): constructor `247-528`, `forward` `530-569`, `conv_ssm_forward` `669-1046`, `Mixer2RMSNormGated` `65-168`, packed loader `mamba_v2_sharded_weight_loader` `171-228`, state shape `1057-1067`, custom op `1074-1098`.

### 2.1 Where the cut is

Stock dataflow: `projected_states = in_proj(h)` (`:536`) packs `[z | x | B | C | dt]` column-wise per rank (`output_sizes = [I, I, GN, GN, nH]`, `:328-340`); `torch.ops.vllm.mamba_mixer2(projected_states, ssm_output, name)` (`:553-557`) reads `projected_states[..., tped_intermediate_size:]` (`:674-678`), i.e. everything but `z`, and writes the ungated scan output `y` into `ssm_output [T, (nH/tp)*hd]` (`:541-548`, `:786-790`); then Python reads `gate = projected_states[..., :tped_intermediate_size]` (`:563`), `hidden_states = self.norm(ssm_output, gate)` (`:564`, product **before** the grouped statistic `:112-139`), `out_proj` (`:567`).

SG cut: the SSM role owns the op input minus `z`; the gate role owns `z`; both own the norm and an `out_proj` shard. The join replaces `:563-564` by `gated = join(y | silu(z))` followed by the gate-less grouped norm.

### 2.2 `MambaMixer2SG` (SSM role) = `MambaMixer2` with role TP and no `z` chunk

```python
@PluggableLayer.register("mamba_mixer2_sg")
class MambaMixer2SG(MambaMixer2):
    def __init__(self, *stock_args, sg_exchange: SGExchange, **stock_kwargs):
        self.sg_exchange = sg_exchange
        super().__init__(*stock_args, tp_size=sg_exchange.tp_size, tp_rank=sg_exchange.tp_rank, **stock_kwargs)   # H2
        self.z_offset = 0                                                                                            # H5
    def _make_in_proj(self, hidden_size, use_bias, quant_config, prefix):        # overrides H3 factory
        return self.sg_exchange.make_column_proj(
            hidden_size, [I, GN, GN, nH], bias=use_bias, quant_config=quant_config, prefix=f"{prefix}.in_proj",
            row_window=RowWindow(offset=I, length=I + 2*GN + nH))                 # chunks 1-4 of the packed checkpoint tensor
    def _make_out_proj(...): return self.sg_exchange.make_row_proj(I, hidden_size, bias=use_bias, quant_config=..., prefix=f"{prefix}.out_proj")
    def _make_norm(...):      return SGGroupedRMSNorm(I, n_groups, use_rms_norm, eps, tp_size=R, tp_rank=role_rank)
```

Exact effects of `tp_size = R, tp_rank = role_rank` inside the stock constructor:

| stock line | expression | value on an SSM rank |
|---|---|---|
| `285-292` | `num_heads % tp == 0`, `n_groups % tp == 0 or n_groups == 1` | role admission (`ShardMap.admits(R)` has already checked it; the `n_groups == 1` escape is closed by `extra_checks`, 2.4) |
| `302-313` | `extra_groups_for_head_shards(n_groups, tp)` | 0 (groups divide) -> `conv_dim = I + 2GN` |
| `315-326` | `conv1d = MergedColumnParallelLinear(K, [I, GN, GN], tp_size=R, tp_rank)` (H3) | conv weight `[(I+2GN)/R, 1, K]`, bias `[(I+2GN)/R]`; stock merged loader shards each chunk by `tp_rank` (`stock:linear.py:771-831`) |
| `328-340` | `in_proj` via `_make_in_proj` | `MergedColumnParallelLinear(H, [I, GN, GN, nH], tp_size=R, tp_rank, quant_config)` with `RowWindow(I, I+2GN+nH)`; the packed checkpoint tensor `[2I+2GN+nH, H]` arrives with `loaded_shard_id=None` (`stock:linear.py:701-769`), the window drops rows `[0, I)`, the fused path splits the rest by `output_sizes` and shards each by `tp_rank` |
| `341-435` | `n_groups == 1` replication path | unreachable (G == 1 refused) |
| `437-445` | conv weight view | unchanged |
| `449-464` | `A [nH/R]` fp32, `D [nH/R]`, `dt_bias [nH/R]` with role loaders (H4) | head shard `[role_rank*nH/R, ...)` |
| `466-473` | `out_proj` via `_make_out_proj` | `RowParallelLinear(I, H, reduce_results=False, skip_bias_add=True, tp_size=R, tp_rank, quant_config)` |
| `475-477` | `norm` via `_make_norm` | role norm, weight `[I/R]`, group statistic local (2.4) |
| `482-490, 517-525` | split sizes `[I/tp, GN/tp, GN/tp]` | `[I/R, GN/R, GN/R]` |
| `504-510` | `num_spec` | 0 (spec decode refused) |
| `513-515` | `tped_intermediate_size = I/R`, `tped_conv_size = (I+2GN)/R`, `tped_dt_size = nH/R` | used by `conv_ssm_forward` `:674-678` with `z_offset = 0` |
| `1057-1067` | `get_state_shape` with `self.tp_size` (H6) | conv `[(I+2GN)/R, K-1]`, temporal `[nH/R, hd, N]` |

Forward of the SSM role (replaces `stock:530-569`):

```python
def forward(self, hidden_states, mup_vector=None):
    assert mup_vector is None                                   # Falcon-H1 only; not in the allow-list
    projected, _ = self.in_proj(hidden_states)                  # [T_pad, (I + 2GN + nH)/R]
    y = torch.zeros((hidden_states.shape[0], self.tped_intermediate_size), dtype=..., device=...)   # zero tail, see 2.5
    torch.ops.vllm.mamba_mixer2(projected, y, _encode_layer_name(self.prefix))                      # stock op, untouched
    output = torch.empty_like(hidden_states)
    torch.ops.vllm.sg_join_project(y, output, _encode_layer_name(self.prefix))
    return output
def sg_tail(self, local, output):                               # called by the op on both roles
    self.sg_exchange.tail(local, output, self.out_proj, post_join=self.norm)   # norm(gated) with no gate argument
```

`conv_ssm_forward` (`stock:669-1046`) is inherited unchanged: the only Python-visible dependency on the missing `z` is the slice at `:675` (H5). Prefill (`:793-956`) and decode (`:959-1046`) paths, prefix-caching state writes (`:872-949`) and the SSD warm-up (`:571-667`, reads `self.num_heads // self.tp_size` and `self.n_groups // self.tp_size` at `:583-584`) all run with role-sized shards.

### 2.3 `MambaMixer2Gate` (gate role; spec-less)

```python
@PluggableLayer.register("mamba_mixer2_gate")
class MambaMixer2Gate(SGGateMixerBase):          # PluggableLayer, NOT MambaBase/AttentionLayerBase -> no KV cache spec
    def __init__(self, *, hidden_size, intermediate_size, n_groups, use_bias, use_rms_norm, rms_norm_eps, quant_config, prefix, sg_exchange):
        self.in_proj = sg_exchange.make_column_proj(hidden_size, [I], bias=use_bias, quant_config=quant_config,
                                                    prefix=f"{prefix}.in_proj", row_window=RowWindow(offset=0, length=I))   # chunk 0 = z
        self.norm = SGGroupedRMSNorm(I, n_groups, use_rms_norm, rms_norm_eps, tp_size=R, tp_rank=role_rank)               # weight [I/R]
        self.out_proj = sg_exchange.make_row_proj(I, hidden_size, bias=use_bias, quant_config=quant_config, prefix=f"{prefix}.out_proj")
        compilation_config.static_forward_context[prefix] = self      # as sg-hybrid:mamba_mixer_gate.py:35-38
    def forward(self, hidden_states):
        z = torch.nn.functional.silu(self.in_proj(hidden_states)[0].float()).to(hidden_states.dtype)   # stock applies silu in fp32 (:112)
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.sg_join_project(z, output, _encode_layer_name(self.prefix))
        return output
    def sg_tail(self, local, output):
        self.sg_exchange.tail(local, output, self.out_proj, post_join=self.norm)
```

What it holds: `in_proj` z-shard `[I/R, H]` (+ bias slice if `use_bias`), `norm.weight [I/R]`, `out_proj [H, I/R]` (+ full bias). What it does not hold: `conv1d`, `A`, `D`, `dt_bias`, `kv_cache`, `model_config/cache_config`. It never reads `forward_context.attn_metadata` (on a hybrid gate rank that dict contains only the attention layers; on the profile run it is `None`; `stock:gpu_model_runner.py:2279-2280, 5915`).

### 2.4 The join and `SGGroupedRMSNorm` (grouped norm without gate, role-sharded)

Stock semantics (`Mixer2RMSNormGated.forward_native`, `stock:97-146`): `x = x * silu(gate.float())` in fp32 (`:112`); if `use_rms_norm`: statistic over groups of `group_size = I/G` channels (`:134-139`), `weight * x` (`:146`). Collective only when `n_groups == 1` (`:116-124`); the fused Triton kernel is used only at `tp == 1 and n_groups == 1` (`:158-168`).

SG semantics: `gated = join(y, silu(z))` (bf16 product via NCCL PRODUCT), then on **both** roles `SGGroupedRMSNorm(gated)`:

```python
class SGGroupedRMSNorm(nn.Module):       # sg/mamba2.py; mirrors Mixer2RMSNormGated minus the gate, with role TP
    def __init__(self, full_hidden_size, full_n_groups, use_rms_norm, eps, *, tp_size, tp_rank):
        assert full_n_groups % tp_size == 0 and full_n_groups > 1      # condition (a): groups stay whole on a role shard
        self.group_size = full_hidden_size // full_n_groups
        self.weight = nn.Parameter(torch.ones(full_hidden_size // tp_size)) if use_rms_norm else None
        set_weight_attrs(self.weight, {"weight_loader": role_sharded_weight_loader(0, tp_rank)})
    def forward(self, x):                   # x: [T_pad, I/R] bf16, already gated
        if not self.use_rms_norm: return x
        return rms_norm_gated(x, self.weight, None, z=None, eps=self.eps, group_size=self.group_size, norm_before_gate=True)
```

`rms_norm_gated` (`stock:ops/layernorm_gated.py:145-172`) accepts `group_size` and `z=None` (grid `(M, ngroups)` at `:121`), computes the statistic in fp32 and is the same kernel stock uses at `tp == 1`. Pure-PyTorch fallback = `stock:134-139, 146` with `gate` removed.

Conditions, stated: (a) `n_groups % R == 0` so every role shard holds whole groups and the statistic is local (Nemotron `G = 8`: R in {1, 2, 4, 8}); (b) `n_groups == 1` is **refused** in `extra_checks` for now (Falcon-H1 family) because it would need a `[T, 1]` fp32 SUM inside each role group (`stock:116-124` over the role group) and the replication loader `:341-435` with role sizes; both are mechanical but untested, and Falcon-H1 also needs `mup_vector` slicing (`:537-538`). Error text: "SG parallelism on Mamba-2 requires n_groups > 1 and n_groups % role_size == 0".

Numerics versus stock, to be measured in section 7: stock forms `x * silu(gate)` in fp32 and feeds the fp32 product to the statistic; the split rounds `y` (bf16, scan output), `silu(z)` (bf16) and their product (NCCL PRODUCT in bf16) before the fp32 statistic. Three bf16 roundings instead of none on the pre-norm product. Expected to sit inside the bf16 TP-vs-TP noise band but it is the first thing to look at if it does not (section 8, R1).

### 2.5 Padding, prefill/decode, dummy runs, CUDA graphs

- **Token padding.** `hidden_states.shape[0]` is already the runner's padded token count `T_pad` on every rank (identical on all ranks by lockstep, code map invariant 1). `y` is allocated at `T_pad` rows; the op writes rows `[0, num_actual_tokens)` (`stock:786-790`), so the tail is whatever the allocation held. Stock uses `torch.empty` (`:541`) and discards those rows after `out_proj`; the SG allocation uses `torch.zeros` so the PRODUCT all-reduce never multiplies uninitialised bf16 patterns (`inf * 0 = nan` only in discarded rows, but zeroing costs one memset and removes a class of flaky assertions). `SGExchange.tail`'s pad step (`sg-hybrid:mamba_sg.py:196-199`) is therefore a no-op here.
- **Prefill vs decode.** Entirely inside the stock op on SSM ranks: decode-first token split `:736-745`, `causal_conv1d_fn` `:810-825`, `mamba_chunk_scan_combined_varlen(..., z=None, ...)` `:848-870`, `causal_conv1d_update` `:991-1003`, `selective_state_update` `:1030-1046`. The join is path-agnostic: it consumes `[T_pad, I/R]` after the op. The gate rank's `silu(in_proj(h))` is elementwise and needs no batch structure; what it does need is that **both roles see the same `T_pad` and the same row order**, which the runner pins give (section 6.1).
- **Profile run (`attn_metadata is None`).** SSM rank: the op warms the SSD kernels and returns without writing `y` (`:719-727`); `y` stays zero; the join op still issues PRODUCT + SUM. Gate rank: `in_proj` -> `silu` -> join op. Same collective sequence on both roles (the Mamba-1 WIP does the same at `sg-hybrid:mamba_mixer.py:316-322`).
- **CUDA graphs.** `FULL_AND_PIECEWISE` default: uniform decode batches are FULL graphs that capture the recurrence op and the join op with their collectives (what the Mamba-1 WIP captured, code map 1.4); mixed/prefill batches are PIECEWISE with both ops eager. The `UNIFORM_BATCH` pin (`sg-hybrid:gpu_model_runner.py:7037-7040`) keeps gate ranks on the same dispatch mode (their own backends would otherwise resolve to `ALWAYS` for FlashAttention). Capture dummy runs (`stock:gpu_model_runner.py:5937-5990`) build Mamba-2 metadata only on SSM ranks (`_build_attention_metadata`, `:2259-2299`); gate ranks see a dict without the mixer's key and must not index it (2.3). Verify capture of the pynccl PRODUCT/SUM on the pair/branch groups (section 8, R3).
- **Metadata the gate rank needs:** none. `Mamba2AttentionMetadata` (`stock:mamba2_attn.py:105-111`, builder `:114-174`) is consumed only inside `conv_ssm_forward` on SSM ranks.

### 2.6 `get_state_shape`, dtypes, prefix caching

- Worker side: `MambaMixer2SG.get_state_shape()` = `mamba2_state_shape(tp_world_size=R, ...)` (H6; `stock:mamba_utils.py:162-187`): conv `[(I + 2GN)/R, K-1]`, temporal `[nH/R, hd, N]`. Nemotron per sequence per layer: conv `6144/R * 3 * 2 B`, temporal `64/R * 64 * 128 * 4 B` (Nemotron defaults the temporal state to fp32, `stock:models/config.py:605-626`): 1+1 2.0 MiB + 36 KiB, 2+2 1.0 MiB + 18 KiB, 4+4 0.5 MiB + 9 KiB; stock TP of the same world size holds half.
- Scheduler side: section 3.4.
- `get_state_dtype` (`stock:1048-1055`) unchanged. Gate role has neither.
- Prefix caching: `mamba_cache_mode="all"` writes intermediate chunk states on SSM ranks only (`:872-949`); nothing role-dependent, but untested with the split (v1 tests run with prefix caching off, as the WIP tests do).

### 2.7 Weight loading on each role (Nemotron names after `hf_to_vllm_mapper`, `stock:nemotron_h.py:809-812`: `backbone -> model`, `A_log -> A`)

| checkpoint tensor (per Mamba layer) | shape | SSM rank | gate rank |
|---|---|---|---|
| `mixer.in_proj.weight` `[2I+2GN+nH, H]` (+ `.bias` if `use_bias`) | 10304 x 2688 | `RowWindow(I, I+2GN+nH)` then fused merged load `[I, GN, GN, nH]` by role rank | `RowWindow(0, I)` then column shard `[I/R]` by role rank |
| `mixer.in_proj.weight_scale_inv` (FP8 block) / `weight_scale` (per-tensor) | `[81, 21]` / scalar | window `(32, 49)` rows / pass-through | window `(0, 32)` / pass-through |
| `mixer.conv1d.weight` `[I+2GN, 1, K]`, `.bias` | 6144 x 1 x 4 | merged loader by role rank (`stock:linear.py:771-831`) | skipped |
| `mixer.A` (from `A_log`), `mixer.D`, `mixer.dt_bias` `[nH]` | 64 | role shard `[nH/R]` (H4) | skipped |
| `mixer.norm.weight` `[I]` | 4096 | role shard `[I/R]` | role shard `[I/R]` |
| `mixer.out_proj.weight` `[H, I]` (+ scales) | 2688 x 4096 | row shard `[H, I/R]` via stock `RowParallelLinear` loaders (`stock:linear.py:1691-1720`) | same |

Gate-rank filter: skip `layers.{i}.mixer.*` names whose suffix does not start with `in_proj.`, `out_proj.`, `norm.` for gate layers (section 3.3). FP8 scalar `weight_scale` for `out_proj` and `in_proj` is replicated as under TP.

### 2.8 Collectives and weight bytes per Mamba-2 block (Nemotron, bf16 weights)

| layout | per-rank mixer params (gate / SSM / stock TP of same world) | collectives per block per rank (stock -> split) |
|---|---|---|
| 1+1 (TP 2) | 22.0 M (44.0 MB) / 27.7 M (55.5 MB) / 19.4 M (38.8 MB) | 1 TP all-reduce `[T,H]` -> 1 pair PRODUCT `[T, 4096]` (8 KiB/token) |
| 2+2 (TP 4) | 11.0 M (22.0 MB) / 13.9 M (27.7 MB) / 9.7 M (19.4 MB) | 1 -> 2 (PRODUCT 4 KiB/token + role SUM 5,376 B/token) |
| 4+4 (TP 8) | 5.5 M (11.0 MB) / 6.9 M (13.9 MB) / 4.8 M (9.7 MB) | 1 -> 2 (PRODUCT 2 KiB/token + role SUM) |

(2+2 figures reproduce agent 4's D.1; 1+1 and 4+4 scale linearly in the sharded terms. The excess is the replicated `out_proj` plus the SSM rank's wider in-projection.)

---

## 3. Nemotron wiring (`stock:nemotron_h.py`)

### 3.1 Mixer selection per `M` layer and the rotation index

`NemotronHModel.__init__` builds layers through `get_layer(prefix)` with `layer_type = config.hybrid_override_pattern[layer_idx]` (`stock:580-596`); `NemotronHMambaDecoderLayer.__init__` constructs `MambaMixer2(...)` directly (`stock:377-393`). Changes:

```python
# NemotronHModel.__init__ (stock:576-600)
family = sg_family_for(vllm_config.model_config)                                  # None when SG is off
mixer_indices = {layer_idx: k for k, layer_idx in enumerate(
    i for i, t in enumerate(config.hybrid_override_pattern) if t == "M")}        # M positions only (DP-M9)
def get_layer(prefix):
    layer_idx = ...; layer_type = ...
    extra = {}
    if layer_type == "M" and family is not None:
        extra["sg_exchange"] = SGExchange.for_mixer(parallel_config, family.shard_map(config), mixer_indices[layer_idx])
    return layer_class(config=config, layer_idx=layer_idx, ..., prefix=prefix, **extra)

# NemotronHMambaDecoderLayer.__init__ (stock:364-395): new kwarg sg_exchange=None
self.mixer = make_mamba2_mixer(hidden_size=..., ssm_state_size=..., ..., quant_config=quant_config,
                               prefix=f"{prefix}.mixer", sg_exchange=sg_exchange)
```

`make_mamba2_mixer` (`sg/mamba2.py`) returns stock `MambaMixer2` when `sg_exchange is None`, `MambaMixer2Gate` when `sg_exchange.is_gate`, else `MambaMixer2SG` (the selection pattern of `sg-hybrid:jamba.py:143-169`). `NemotronHMambaDecoderLayer.forward` (`stock:397-410`) is unchanged: both SG classes return `output` like stock. The other three layer classes (`stock:265-362, 490-532`) do not receive the kwarg (`get_layer` passes it only for `M`), so their signatures stay as they are.

Rotation consequence for Nemotron 3 Nano (pattern `MEMEM*EMEMEM*...`, 23 `M`, 23 `E`, 6 `*`): mixer `k` is SSM on ranks `{R..2R-1}` when `k` is even and on `{0..R-1}` when odd; a rank is SSM in 12 (even-`k` set) or 11 mixers.

### 3.2 MoE, attention, MLP: untouched

`NemotronHMoE` (`stock:131-262`), `NemotronHAttention` (`:413-487`), `NemotronHMLP` (`:91-128`) run stock TP over the whole TP group on both roles (the Jamba precedent, agent 4 A.4). Their collectives (`FusedMoE` final reduce with the shared expert folded in `:186-194, 217-240`; `o_proj` `:456-462`; `down_proj` `:113-121`) are TP-wide SUMs issued identically on every rank, so lockstep holds. The block boundary hands a replicated `[T, H]` to the next layer on every rank, which is what the split's two role-group reductions also produce.

Sequence-parallel MoE must be off: `NemotronHMoE` reads `parallel_config.use_sequence_parallel_moe` (`:153`) and chunks/all-gathers the hidden states (`:246-247, 256-260`); the property is true only with `enable_expert_parallel` and an all2all backend from the list in `stock:config/parallel.py:672-684`, default backend `allgather_reducescatter` (`:193`) is on that list, so **EP on implies SP on for Nemotron**. Fence H9 refuses the combination; the Nemotron SG runs use EP off (the WIP Jamba fairness runs used EP, but `JambaMoE` ignores the SP flag).

### 3.3 Weight loading filter for gate ranks

`NemotronHForCausalLM.load_weights` wraps `AutoWeightsLoader(self, skip_prefixes=["mtp"])` (`stock:967-969`) and `NemotronHModel.load_weights` (`stock:701-791`) receives names relative to the model (`layers.{i}.mixer.conv1d.weight`, ...). Add the generator filter at the top of `NemotronHModel.load_weights`, following `sg-hybrid:mamba.py:300-316`:

```python
gate_layers = {f"layers.{i}" for i, layer in enumerate(self.layers) if isinstance(getattr(layer, "mixer", None), MambaMixer2Gate)}
def filtered(weights):
    for name, w in weights:
        layer_name, sep, rest = name.partition(".mixer.")
        if sep and layer_name in gate_layers and not rest.startswith(("in_proj.", "out_proj.", "norm.")):
            continue                                   # conv1d.*, A, D, dt_bias never exist on a gate rank
        yield name, w
```

The per-tensor row windows and shard remaps of 2.7 live in the projections themselves, so no further name logic is needed. `loaded_params` accounting: skipped names are not reported as loaded, exactly as the WIP does for Jamba (`sg-hybrid:jamba.py:468-474`); the default loader's missing-weight check runs against the module's own parameters, which the gate module does not have.

### 3.4 Scheduler-side state shape and page planning

`NemotronHForCausalLM.get_mamba_state_shape_from_config` (`stock:842-870`) passes `tp_world_size=parallel_config.tensor_parallel_size` (`:863`). Change to `parallel_config.tensor_parallel_ssm_size or parallel_config.tensor_parallel_size` (the Jamba form, `sg-hybrid:jamba.py:634-635`). Consumers: `_align_hybrid_block_size` (`stock:platforms/interface.py:853-862`, Mamba page from the model class) and the hybrid allocator; with the SSM size the scheduler's page equals the worker's `MambaSpec` page (`stock:kv_cache_interface.py:706-715` asserts `page_size_padded >= page_size`).

Capacity consequence (Nemotron, fp32 temporal state, no prefix caching, attention page per token `2 (k,v) x 1 kv head per rank x 128 x 2 B = 512 B` at TP >= 2, since the 2 kv heads are replicated one per rank, `stock:nemotron_h.py:430-438`): the Mamba page per sequence per layer at 2+2 is 1.0 MiB + 18 KiB versus 0.5 MiB + 9 KiB under TP 4, so the attention block size doubles (`stock:interface.py:895-909`) and the uniform page doubles: half the blocks at equal budget. With `_merge_rotated_mamba_groups` the per-request block demand drops from 5 to 3 groups (section 6.3), which recovers part of it. Measure in the capacity probe; not a correctness issue.

### 3.5 Allow-list and divisibility (`config/model.py`, H10)

Replace the hard-coded tuple at `sg-hybrid:config/model.py:1224-1236` and the Mamba-1-only divisibility at `:1237-1249` by:

```python
family = sg_family_for(self)
if family is None or self.model_impl == "transformers":
    raise ValueError("Mamba SSM-gate parallelism supports MambaForCausalLM, FalconMambaForCausalLM, JambaForCausalLM, "
                     "NemotronHForCausalLM, Qwen3_5MoeForConditionalGeneration (native implementations).")
R = parallel_config.tensor_parallel_gate_size   # == ssm_size after H8
if not family.shard_map(self.hf_text_config).admits(R): raise ValueError(<family-specific message>)
family.extra_checks(self.hf_text_config, parallel_config)
```

Nemotron entry: `shard_map = ShardMap(total=mamba_num_heads*mamba_head_dim, unit=mamba_head_dim, bundle=mamba_num_heads // n_groups)`; `extra_checks`: `n_groups > 1` (G == 1 refused), `"M" in hybrid_override_pattern`, no `get_nemotron_h_config_for_layer` heterogeneity (Puzzle variants out of scope, `stock:282-284, 336-337`), `mamba_proj_bias`/`use_bias` any. Messages: "Nemotron-H SG parallelism requires mamba_num_heads (64) and n_groups (8) divisible by the role size (R)"; for Nemotron 3 Nano this admits R in {1, 2, 4, 8}, i.e. 1+1, 2+2, 4+4 (and 8+8, untested).

Attention heads are checked by the existing `total_num_attention_heads % tensor_parallel_size` rule (`sg-hybrid:config/model.py:1251-1258`); Nemotron 32 q / 2 kv heads admit TP 2, 4, 8 (`stock:nemotron_h.py:425-438`).

### 3.6 Other Nemotron details

- `NemotronHForCausalLMConfig` forces `mamba_ssm_cache_dtype = float32` unless the user overrides (`stock:models/config.py:605-632`). Keep it for the SG runs so the comparison with stock TP is like for like; the user may set `--mamba-ssm-cache-dtype bfloat16` on both arms to halve the state (agent 4, open question 8).
- MTP (`mtp.*` weights skipped at `stock:721, 968`; spec decode refused by the fence): unchanged.
- `SupportsLoRA`: LoRA refused by the fence (`sg-hybrid:config/vllm.py:934-942`).
- Chunk size: `get_mamba_chunk_size()` reads `chunk_size` (`stock:config/model.py:1463-1478`; NemotronH sets `self.chunk_size = mamba_chunk_size`, default 256); the Mamba-2 builder asserts it exists (`stock:mamba2_attn.py:127-131`) on SSM ranks only.


---

## 4. GDN adapter for `QwenGatedDeltaNetAttention` (`sg/gdn.py`)

Stock reference points (`stock:qwen_gdn_linear_attn.py`): base class `gdn/base.py:22-58` (tp `:33-34`), constructor `434-566`, factories `create_qkvz_proj` `568-592` / `create_ba_proj` `594-616`, `maybe_disable_tp` `618-634`, `split_ba` `636-644`, `prepare_gdn_attention_core_inputs` `697-808`, `_output_projection` `852-869`, `forward_cuda` `907-965`, `_warmup_prefill_kernels` `1066-1193`, `_forward_core` `1258-1575`, custom op `1697-1754`, state shape `421-432`.

### 4.1 Where the cut is

Qwen3.5 (`gqa_interleaved_layout=False`, `stock:qwen3_5.py:141`): `mixed_qkvz = in_proj_qkvz(h)` with `output_sizes = [K, K, V, V]` (`:581-592`), `ba = in_proj_ba(h)` (`:922`); `mixed_qkv, z = mixed_qkvz.split([(2K+V)/tp, V/tp])` (`:935-938`); `torch.ops.vllm.qwen_gdn_attention_core(mixed_qkv, b, a, core_attn_out, name)` (`:954-960`) writes `core_attn_out [T, V/tp, dv]` (zero-initialised `:948-952`) and never sees `z`; `_output_projection(core_attn_out, z)` = `norm(y.view(-1, dv), z.view(-1, dv))` per value head with `norm_before_gate=True` (`:537-544`, `:862-867`) then `out_proj` (`:868`).

SG cut: SSM ranks own `q, k, v, b, a`, conv, recurrence, states and the 128-element norm weight; gate ranks own `z`; both own an `out_proj` shard. Join = `rmsnorm_head(y) * w` on the SSM rank (norm first, exactly the stock order), pair PRODUCT with `silu(z)` from the gate rank, `out_proj`, role SUM.

### 4.2 `QwenGDNAttentionSG` (SSM role)

```python
@PluggableLayer.register("qwen_gdn_attention_sg")
class QwenGDNAttentionSG(QwenGatedDeltaNetAttention):
    def __init__(self, config, vllm_config, prefix, *, sg_exchange: SGExchange, reduce_results=True):
        self.sg_exchange = sg_exchange
        super().__init__(config, vllm_config, prefix, gqa_interleaved_layout=False, reduce_results=False,
                         tp_size=sg_exchange.tp_size, tp_rank=sg_exchange.tp_rank)          # H7
    def create_qkvz_proj(self, hidden_size, key_dim, value_dim, quant_config, prefix):      # overrides stock:568-592
        return self.sg_exchange.make_column_proj(hidden_size, [key_dim, key_dim, value_dim], bias=False,
                                                 quant_config=quant_config, prefix=prefix)   # prefix stays ".in_proj_qkvz"
    def create_ba_proj(...): stock body with tp_size/tp_rank = role (H7); disable_tp semantics unchanged (:618-634)
    # out_proj: make_row_proj(value_dim, hidden_size, bias=False, quant_config, prefix=f"{prefix}.out_proj")
```

Effects of `tp_size = R, tp_rank = role_rank` in the inherited code:

| stock line | expression | SSM-role value |
|---|---|---|
| `467-474` | `conv1d = ColumnParallelLinear(K_conv, 2*key_dim + value_dim, tp_size=R, tp_rank)` (H7) | conv weight `[(2K+V)/R, 1, 4]` |
| `503-511` | `mamba_v2_sharded_weight_loader([qk, qk, v], self.tp_size, self.tp_rank)` | already role-aware once `self.tp_*` are role values |
| `517-528` | `dt_bias [V/R]`, `A_log [V/R]` with role loaders (H7) | v-head shard |
| `537-544` | `RMSNormGated(head_v_dim, group_size=None, norm_before_gate=True)` | unchanged: weight `[dv]` replicated, loaded by `default_weight_loader` |
| `546-554` | `out_proj` | `RowParallelLinear(V, H, reduce_results=False, skip_bias_add=True, tp_size=R, tp_rank, quant_config)` |
| `421-432` | `get_state_shape` | conv `[(2K+V)/R, 3]`, temporal `[V/R, dv, dk]` |
| `636-644` | `split_ba` slicing for the replicated Marlin case | role slice |
| `935-937` | qkv/z split | replaced in `forward_cuda` (below) |
| `1097-1098, 1432, 1605-1606` | `num_k_heads // self.tp_size`, `num_v_heads // self.tp_size` | role head counts |

Forward (replaces `stock:907-965`; CUDA only, the XPU/CPU/ROCm-AITER variants `:871-905, 967-1064, 1195-1256` are not supported with SG and should raise):

```python
def forward_cuda(self, hidden_states):
    T = hidden_states.shape[0]
    mixed_qkv, _ = self.in_proj_qkvz(hidden_states)        # [T_pad, (2K+V)/R]  -- no z chunk
    ba, _ = self.in_proj_ba(hidden_states); b, a = self.split_ba(ba); b = b.contiguous(); a = a.contiguous()
    y = torch.zeros((T, self.num_v_heads // self.tp_size, self.head_v_dim), dtype=hidden_states.dtype, device=...)
    torch.ops.vllm.qwen_gdn_attention_core(mixed_qkv, b, a, y, layer_name=_encode_layer_name(self.prefix))   # stock op
    normed = self.norm(y.view(-1, self.head_v_dim), None).view(T, -1)        # rmsnorm_head(y) * w, no gate (norm_before_gate)
    output = torch.empty_like(hidden_states)
    torch.ops.vllm.sg_join_project(normed, output, _encode_layer_name(self.prefix))
    return output
def sg_tail(self, local, output): self.sg_exchange.tail(local, output, self.out_proj)     # no post_join for GDN
```

`RMSNormGated` (`stock:layernorm.py:169-229`) takes `z: Tensor | None` and returns `norm(x) * w` when `z is None` (the FLA kernel path `stock:fla/ops/layernorm_guard.py:159-165` only multiplies when `HAS_Z`), so the SSM-side norm is the stock kernel with the gate branch compiled out. `_forward_core` (`stock:1258-1575`) is inherited unchanged; conv (`:1322-1388`), `fused_post_conv_prep` with `num_k_heads = K/R` (`:1420-1442`), prefill `chunk_gated_delta_rule` (`:1513-1530`) and decode `fused_sigmoid_gating_delta_rule_update` (`:1538-1557`) all read role-sized tensors; the packed decode fast path (`:1284-1296`, `:1642-1694`) likewise.

### 4.3 `QwenGDNGate` (gate role; spec-less)

```python
@PluggableLayer.register("qwen_gdn_gate")
class QwenGDNGate(SGGateMixerBase):
    def __init__(self, config, vllm_config, prefix, *, sg_exchange):
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        self.in_proj_qkvz = sg_exchange.make_column_proj(config.hidden_size, [value_dim], bias=False,
            quant_config=vllm_config.quant_config, prefix=f"{prefix}.in_proj_qkvz", shard_remap={3: 0})   # in_proj_z arrives as shard 3
        self.out_proj = sg_exchange.make_row_proj(value_dim, config.hidden_size, bias=False, quant_config=..., prefix=f"{prefix}.out_proj")
        self.activation = getattr(config, "output_gate_type", "silu")     # "swish" == "silu"; "sigmoid" supported (stock:530-535)
        compilation_config.static_forward_context[prefix] = self
    def forward(self, hidden_states):
        z = self.in_proj_qkvz(hidden_states)[0]                            # [T_pad, V/R]
        g = (F.silu(z.float()) if self.activation == "silu" else torch.sigmoid(z.float())).to(z.dtype)
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.sg_join_project(g, output, _encode_layer_name(self.prefix))
        return output
    def sg_tail(self, local, output): self.sg_exchange.tail(local, output, self.out_proj)
```

Holds `in_proj_qkvz` z-shard `[V/R, H]` (the parameter keeps the stock name so the mapper, `packed_modules_mapping` `stock:qwen3_5.py:402-405` and quant exclusions resolve identically) and `out_proj [H, V/R]`. Does not hold `in_proj_ba`, `conv1d`, `A_log`, `dt_bias`, `norm`, `kv_cache`. Reads no metadata.

### 4.4 `norm_before_gate` semantics, stated exactly

Stock kernel (`stock:fla/ops/layernorm_guard.py:111-168`): `x` fp32 -> `rstd = rsqrt(mean(x^2) + eps)` over the `dv` channels of one head -> `y = x * rstd * w` -> `y *= z * sigmoid(z)` (fp32) -> store bf16. One rounding.

Split: SSM computes `y_hat = x * rstd * w` and stores bf16 (rounding 1); gate computes `silu(z)` in fp32 and stores bf16 (rounding 2); NCCL PRODUCT multiplies two bf16 values and stores bf16 (rounding 3). The *order* (norm before gate, statistic over ungated `y`) is preserved exactly because the statistic never sees `z`; the only difference is the three roundings of the final product. Alternative with identical numerics: ship raw `y` and both roles run the fused kernel with `z` after a pair all-gather (same bytes, section 8 R1).

### 4.5 `in_proj_ba`, `A_log`, `dt_bias`, conv: SSM only

All recurrence-path tensors (DP-G1): `in_proj_ba` (`MergedColumnParallelLinear(H, [V, V], tp_size=R)` or replicated under Marlin `:618-634`), `conv1d` over `[q | k | v]` (`:467-474`), `A_log`/`dt_bias [V/R]`, the delta-rule gates `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)` (`:1757-1826`, fused in the kernels) are untouched and live on SSM ranks only. Checkpoint names: `in_proj_b`, `in_proj_a` -> `in_proj_ba` shards 0, 1 (`stock:qwen3_5.py:216-217`).

### 4.6 `out_proj`, the role reduce, and why SP-MoE must be off

`out_proj` per role as in 1.5. The stock decoder layer passes `reduce_results = not use_attn_reduce_scatter_for_moe` (`stock:qwen3_5.py:130-134, 142`; `stock:qwen3_next.py:427-431, 439`) and, under sequence-parallel MoE, reduce-scatters the mixer output over the TP group and chunks the residual (`stock:qwen3_next.py:535-543`), then the MoE consumes the chunk (`:547-551`) and the next layer all-gathers (`stock:qwen3_next.py:671-680`). A role-group SUM produces a replicated `[T, H]`, not a TP-wide partial sum, so the reduce-scatter would double-count. Fence H9 refuses `use_sequence_parallel_moe` with SG; since Qwen3.5 is MoE in every layer, EP (which turns SP on with the default all2all backend) is off in v1. The SG adapters always construct `out_proj` with `reduce_results=False` and ignore the layer's `reduce_results` argument (asserting it is `True`).

### 4.7 State shapes

Worker: `gated_delta_net_state_shape(R, K, V, dk, dv, conv_kernel, num_spec=0)` (`stock:mamba_utils.py:213-234`): conv `[(2*K*dk + V*dv)/R, 3]`, temporal `[V/R, dv, dk]`. Qwen3.5 per sequence per layer (bf16 state unless the checkpoint's `mamba_ssm_dtype` says otherwise, `stock:models/config.py:744-768`): 1+1 `8192 x 3 x 2 B = 48 KiB` + `32 x 128 x 128 x 2 B = 1 MiB`; 2+2 24 KiB + 512 KiB; 4+4 12 KiB + 256 KiB. Over 30 GDN layers at 2+2: 15.7 MiB per sequence per SSM rank (stock TP 4: 7.9 MiB per rank).

Scheduler: section 5.4.

### 4.8 Head constraints (restated for the allow-list)

`V % R == 0` (gate shards by v-head; `A_log`, `dt_bias`), `K % R == 0` (`fused_post_conv_prep(num_k_heads = K/R)` `:1432`, the interleaved view `:655, 665`), co-location of each k-head's `V/K` v-heads holds automatically for the `[q, k, v, z]` packing because `ShardMap(total=V*dv, unit=dv, bundle=V/K).admits(R)` is exactly `V % R == 0 and K % R == 0` (1.3). Qwen3.5-35B-A3B (`K` 16, `V` 32): R in {1, 2, 4, 8, 16}; the attention (`16 q / 2 kv heads of 256`) adds `TP % 2 == 0`.

### 4.9 Metadata on spec-less ranks, MTP off

`GDNAttentionMetadata` (`stock:gdn_attn.py:41-79`) is built per step only for layers in the SSM rank's GDN cache group (`stock:gpu_model_runner.py:2259-2299`); the gate rank has no GDN group and reads nothing. With `speculative_config is None` (fence), `num_spec = 0` (`stock:gdn/base.py:43-47`, builder `:106-111`), the builder's reorder threshold stays 1 (`:85, 112`) and the spec branches of `build` (`:189-327`) and `_forward_core` (`:1327-1355, 1453-1473`) are dead code. No spec-aware design is needed or proposed (user constraint 2). `mamba_cache_mode="all"` is refused by the model itself (`stock:qwen3_5.py:306-310`); `align` or `none` only.

### 4.10 Collectives and weight bytes per GDN block (Qwen3.5, bf16 weights)

| layout | per-rank mixer params (gate / SSM / stock TP of same world) | collectives per block per rank (stock -> split) |
|---|---|---|
| 1+1 (TP 2) | 16.8 M (33.6 MB) / 25.3 M (50.6 MB) / 16.9 M (33.8 MB) | 1 TP all-reduce `[T,H]` -> 1 pair PRODUCT `[T, 4096]` (8 KiB/token) |
| 2+2 (TP 4) | 8.4 M (16.8 MB) / 12.7 M (25.3 MB) / 8.4 M (16.9 MB) | 1 -> 2 (PRODUCT 4 KiB/token + role SUM 4,096 B/token) |
| 4+4 (TP 8) | 4.2 M (8.4 MB) / 6.3 M (12.7 MB) / 4.2 M (8.4 MB) | 1 -> 2 (PRODUCT 2 KiB/token + role SUM) |

(2+2 reproduces agent 4's D.2. The GDN gate rank breaks even on weight bytes because `z` is a third of `in_proj_qkvz`.)

---

## 5. Qwen3.5 wiring (`stock:qwen3_5.py`, `stock:qwen3_next.py`)

### 5.1 Layer types and the mixer index

`Qwen3_5Model.__init__` builds `Qwen3_5DecoderLayer(vllm_config, layer_type=config.layer_types[idx], prefix)` (`stock:qwen3_5.py:242-251`); the layer constructs `QwenGatedDeltaNetAttention(..., gqa_interleaved_layout=False, reduce_results=...)` for `"linear_attention"` (`:136-143`). Changes:

```python
# Qwen3_5Model.__init__
family = sg_family_for(vllm_config.model_config)
mixer_indices = {i: k for k, i in enumerate(i for i, t in enumerate(config.layer_types) if t == "linear_attention")}
def get_layer(prefix):
    idx = extract_layer_index(prefix); layer_type = config.layer_types[idx]
    sg_exchange = (SGExchange.for_mixer(parallel_config, family.shard_map(config), mixer_indices[idx])
                   if family is not None and layer_type == "linear_attention" else None)
    return Qwen3_5DecoderLayer(vllm_config, layer_type=layer_type, prefix=prefix, sg_exchange=sg_exchange)

# Qwen3_5DecoderLayer.__init__ (stock:112-197): new kwarg sg_exchange=None; at :136-143
self.linear_attn = make_gdn_mixer(config, vllm_config, prefix=f"{prefix}.linear_attn", gqa_interleaved_layout=False,
                                  reduce_results=not self.use_attn_reduce_scatter_for_moe, sg_exchange=sg_exchange)
```

`make_gdn_mixer` returns stock `QwenGatedDeltaNetAttention` / `QwenGDNGate` / `QwenGDNAttentionSG`. The attribute stays `self.linear_attn` so `Qwen3NextDecoderLayer.forward` (`stock:qwen3_next.py:491-569`, inherited) is unchanged (`:515-516`). Qwen3.5-35B-A3B: 30 GDN layers in the pattern `(GGGA) x 10` -> mixer index `k` = position among the 30; each rank is SSM in 15.

`Qwen3NextDecoderLayer` / `Qwen3NextModel` (`stock:qwen3_next.py:402-628`) are left alone in v1 (interleaved layout, R7).

### 5.2 Weight filter

`Qwen3_5Model.load_weights` (`stock:263-277`) receives names relative to the model after the outer prefix mapping (`model.language_model. -> language_model.model.`, `stock:qwen3_vl.py:1692-1698`; the `Qwen3_5MoeForCausalLM` loader then descends into `model`, `stock:368-373`), so the GDN names are `layers.{i}.linear_attn.{in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv1d, A_log, dt_bias, norm, out_proj}.*` **before** the stacked mapper (`:212-219`) renames `in_proj_qkv -> in_proj_qkvz (0,1,2)`, `in_proj_z -> in_proj_qkvz 3`, `in_proj_b/a -> in_proj_ba 0/1`. Filter before the mapper:

```python
gate_layers = {f"layers.{i}" for i, l in enumerate(self.layers) if isinstance(getattr(l, "linear_attn", None), QwenGDNGate)}
ssm_layers  = {f"layers.{i}" for i, l in enumerate(self.layers) if isinstance(getattr(l, "linear_attn", None), QwenGDNAttentionSG)}
def filtered(weights):
    for name, w in weights:
        layer_name, sep, rest = name.partition(".linear_attn.")
        if sep and layer_name in gate_layers and not rest.startswith(("in_proj_z.", "out_proj.")): continue
        if sep and layer_name in ssm_layers and rest.startswith("in_proj_z."): continue
        yield name, w
```

The remaining tensors then load through the stock machinery: `in_proj_qkv.*` -> `in_proj_qkvz` with tuple shard `(0,1,2)` on the SSM role (`[K, K, V]` projection, fused path `stock:linear.py:701-769` / `880-916`), `in_proj_z.*` -> shard 3 remapped to 0 on the gate role (1.6 item 3), `in_proj_b/a` -> `in_proj_ba` shards 0/1 (role tp), `conv1d.weight` via the mamba-v2 loader with role tp, `A_log`/`dt_bias` via role loaders, `norm.weight [dv]` default loader, `out_proj.*` row shards. FP8 checkpoints: `weight_scale_inv`/`weight_scale` tensors carry the same names and shard ids and take the same paths (`BlockQuantScaleParameter` handling in `stock:linear.py:740-744, 778-782, 906-911, 925-929`; the `[V, V] = [32, 32]`-row `in_proj_ba` already triggers `allow_fp8_block_shape_mismatch` under stock TP, `stock:linear.py:511-536`, and does so equally with role sizes).

### 5.3 MoE: SP disabled; attention untouched

`Qwen3NextSparseMoeBlock` (`stock:qwen3_next.py:102-227`) runs stock TP on all ranks; `is_sequence_parallel` (`:117`) must be False (H9, 4.6). `Qwen3NextAttention` (`:230-399`) stock TP; its per-head sigmoid output gate is not touched. Layer-scale, norms, embeddings, LM head unchanged.

### 5.4 Scheduler-side state shape; MTP refused

- `Qwen3_5ForConditionalGeneration.get_mamba_state_shape_from_config` (`stock:qwen3_5.py:532-552`): `tp_size = parallel_config.tensor_parallel_ssm_size or parallel_config.tensor_parallel_size` at `:538`; `num_spec` stays as is (0 with the fence). Same one-line change in `Qwen3NextForCausalLM` (`stock:qwen3_next.py:859`) for consistency.
- MTP: `speculative_config` refused by `sg-hybrid:config/vllm.py:934-942`; `mtp.*` weights are skipped by the loaders (`stock:qwen3_5.py:368-373, 514-519`). No change.
- Page planning follows the state shape (`stock:interface.py:853-862`); `mamba_cache_mode` is `align` or `none` for Qwen3.5.

### 5.5 Allow-list entry (`sg/registry.py`, consumed by H10)

`gdn` family: architectures `("Qwen3_5MoeForConditionalGeneration",)` (optionally `"Qwen3_5ForConditionalGeneration"`, the dense Qwen3.5 which shares every GDN line); `shard_map = ShardMap(total=linear_num_value_heads*linear_value_head_dim, unit=linear_value_head_dim, bundle=linear_num_value_heads // linear_num_key_heads)`; `extra_checks`: `linear_num_value_heads % linear_num_key_heads == 0`, `"linear_attention" in layer_types`, `output_gate_type in ("silu", "swish", "sigmoid")`, `not parallel_config.use_sequence_parallel_moe` (also in H9), `speculative_config is None` (also in the fence), `mamba_cache_mode != "all"`. Hidden config access through `hf_text_config` (the conditional-generation wrapper has a `text_config`, `stock:qwen3_5.py:121, 224-226`). For Qwen3.5-35B-A3B this admits R in {1, 2, 4, 8, 16}: 1+1, 2+2, 4+4.

---

## 6. Runner / scheduler generalisation

### 6.1 `gpu_model_runner.py` (two name-keyed pins)

Both WIP pins are already correct in value for the new families; only the class names are Mamba-1:

- `sg-hybrid:gpu_model_runner.py:7037-7040` sets `min_cg_support = AttentionCGSupport.UNIFORM_BATCH`, `min_cg_attn_backend = Mamba1AttentionBackend.__name__`. All three Mamba builders declare `UNIFORM_BATCH` (`stock:mamba_attn.py:82` for Mamba-1/2, `stock:gdn_attn.py:83` for GDN), so the floor is right; replace the name by `get_mamba_attn_backend(sg_family_for(self.model_config).backend).__name__` (`vllm.v1.attention.selector.get_mamba_attn_backend`, as used by `stock:abstract.py:63-65`) (`MambaAttentionBackendEnum` values `stock:registry.py:176-180`) so logs and the resolution message name the right backend. On a hybrid gate rank the loop over `attention_backends` (`:7042-7053`) sees only the attention backend; the pin keeps the floor at `UNIFORM_BATCH`.
- `sg-hybrid:gpu_model_runner.py:7099-7103` appends `Mamba1AttentionMetadataBuilder.reorder_batch_threshold` (1). `BaseMambaAttentionMetadataBuilder.reorder_batch_threshold = 1` (`stock:mamba_attn.py:81`, inherited by `Mamba2AttentionMetadataBuilder` `stock:mamba2_attn.py:114-117`) and `GDNAttentionMetadataBuilder.reorder_batch_threshold = 1` (`stock:gdn_attn.py:85`); with spec decode off `_init_reorder_batch_threshold(1, False)` leaves it at 1 (`stock:mamba_attn.py:162`, `stock:gdn_attn.py:112`). Replace by `get_mamba_attn_backend(family.backend).get_builder_cls().reorder_batch_threshold`. Effect: gate ranks of hybrids (whose only builder is the attention backend) still reorder decodes first (`stock:gpu_model_runner.py:1119-1127`), which the exchange's row alignment requires (code map invariant 3).
- Nothing else in the runner is Mamba-1-specific: `_build_attention_metadata` returns `{}` for spec-less workers (`stock:2279-2280`) and per-layer dicts otherwise; `get_kv_cache_spec` collects `AttentionLayerBase` instances (`stock:7673`), which excludes the gate classes; the `MambaSpec` tensor carving (`stock:7325-7345`) runs only where specs exist.

### 6.2 `kernel_warmup.py`

The FlashInfer warm-up guard `and not worker.vllm_config.parallel_config.enable_sg_parallel` (`stock:kernel_warmup.py:134-139`) is family-agnostic: it exists because gate ranks of a hybrid may have only FlashInfer groups while SSM ranks have Mamba groups, and all ranks must agree on whether to run the extra dummy forward (its collectives would otherwise be unmatched). Nemotron and Qwen3.5 are exactly that situation. No change. (`_warmup_ll_bf16_router_gemm` `:122-123` and `minimax_m3_msa_warmup` `:111` are collective-free.)

### 6.3 `kv_cache_utils.py`

- `_merge_rotated_mamba_groups` (`sg-hybrid:2051-2080`, called at `:2146-2149` when `sg_rotate_roles`) compares `KVCacheGroupSpec.kv_cache_spec` by equality (`MambaSpec` dataclass: shapes, dtypes, `page_size_padded`, `mamba_type`, `mamba_cache_mode`, `num_speculative_blocks`, `stock:kv_cache_interface.py:698-705`) and merges Mamba groups whose combined width fits the widest group on every worker. It is independent of `mamba_type`, so Mamba-2 and GDN specs merge the same way as Mamba-1. Worked through the global grouping rule `_get_kv_cache_groups_uniform_page_size` (`sg-hybrid:1138-1257`: `group_size = min layers per type` unless `max < 1.5 * min`; groups are `layers[i::num_groups]`):
  - Nemotron 3 Nano: attention 6, Mamba-2 23 -> `group_size = 6`, Mamba groups `{k : k mod 4 == i}` for `i = 0..3` (sizes 6, 6, 6, 5 + one padding), 1 attention group. Under 2+2 rotation the SSM set is parity-keyed (3.1), and each Mamba group has one parity, so a worker holds all or none of a group: merge `(0,1)` and `(2,3)` -> **3 groups** (width 6 everywhere). Blocks per request 3 instead of 5; `num_blocks = memory // page // 6` unchanged (`sg-hybrid:1404-1412`).
  - Qwen3.5-35B-A3B: attention 10, GDN 30 -> `group_size = 10`, GDN groups `{k : k mod 3 == i}`, 10 layers each; each worker holds 5 of each; merge `(0,1)` (5+5 <= 10), group 2 stays -> **3 groups** (widths 10, 5, 10). Blocks per request 3 instead of 4.
  - 1+1 and 4+4 behave identically (rotation is parity-keyed for every equal split).
  - No code change; add the two patterns to `tests/v1/core/test_kv_cache_utils.py` next to the Jamba case (`sg-hybrid` diff, `test_jamba_rotated_mamba_groups_reuse_gate_slots`).
- Spec-less gate workers in pure-Mamba models are already tolerated (`:2150-2154` empty memory groups, `:2207-2214` `min_num_blocks` over spec-bearing workers). Hybrid gate workers carry attention specs and are ordinary workers.
- `_project_kv_cache_groups_to_worker` (`:2009-2048`) and the merged-spec assertion (`:2120-2129`, "same layer -> same spec across workers") hold because a Mamba layer exists on either SSM ranks (one spec) or nowhere.

### 6.4 `platforms/interface.py`

`_align_hybrid_block_size` (`stock:765-934`) derives the Mamba page from `model_cls.get_mamba_state_shape_from_config` (`:853-862`) and pads it to the attention page (`:914-934`); with 3.4 and 5.4 it sees the SSM-role shape and no SG-specific code is needed. Expect the log line "Setting attention block size to N tokens" to show twice the stock value at 2+2 (Nemotron fp32 state, 512 B attention page per token: stock TP 4 Mamba page 533,504 B -> `16 * cdiv(533504, 16 * 512)` = 1,056 tokens; split 2+2 Mamba page 1,067,008 B -> 2,096 tokens).

### 6.5 Config and flags

Already covered: H8 (equal roles), H9 (SP-MoE and custom projections), H10 (allow-list via the registry). Flags themselves (`--enable-sg-parallel`, `--sg-rotate-roles`, `--tensor-parallel-ssm-size`, `--tensor-parallel-gate-size`, `--sg-custom-projections`; `sg-hybrid:arg_utils.py:474-476, 1020-1027, 2118-2120`) are unchanged.


---

## 7. Tests

All e2e tests are bf16 (user constraint 3), eager (`enforce_eager=True`, as the WIP tests), chunked prefill on with a small `max_num_batched_tokens` so that the long prompt is still prefilling when the short one decodes (the WIP fixture pattern, `sg-hybrid:test_mamba_sg_parallel.py:127-130, 229-233`), prefix caching off, `distributed_executor_backend="mp"`, `worker_extension_cls` for ownership RPCs. New file `tests/v1/e2e/general/test_sg_hybrid_parallel.py`; CPU unit tests in `tests/model_executor/mamba/test_sg_core.py` and additions to `tests/v1/core/test_kv_cache_utils.py`.

### 7.1 CPU unit tests (no GPU)

1. `ShardMap.admits` tables: Nemotron dims `(4096, 64, 8)` -> admits 1, 2, 4, 8, rejects 3, 16; Qwen3.5 `(4096, 128, 2)` -> admits 1..16 powers of two; Mamba-2 with `G = 4, nH = 64`: admits 1, 2, 4, rejects 8 (groups).
2. Rotation/geometry for `(TP, gate) in {(2,1), (4,2), (8,4)}`: extend `test_mamba_sg_rotation_keeps_shards_aligned` (`sg-hybrid:21-77`) to assert the pair property for `(8, 4)` and that `SGExchange(ShardMap(...)).tp_rank` equals the stock-style role rank for every physical rank and mixer index (this is the only place 4+4 is exercised).
3. `RowWindow` loaders against a synthetic packed `[2I+2GN+nH, H]` tensor for `R in {1, 2, 4}`: gate shard equals `W[rank*I/R:(rank+1)*I/R]`, SSM shard equals the stock `MergedColumnParallelLinear` result on `W[I:]` with `tp_size=R`; FP8 block scales `[rows/128, cols/128]` windowed consistently; per-tensor scalar passes through. Shard remap `{3: 0}` loads `in_proj_z` into a `[V]`-only projection identically to a plain column shard.
4. Role-aware `sharded_weight_loader`: `A_log`, `dt_bias`, `norm.weight` slices for rank `r` of `R`.
5. Registry: `sg_family_for` on fake `ModelConfig`s with the five architectures; `verify_with_parallel_config` error messages for `n_groups == 1`, `3+1`, `Qwen3NextForCausalLM`, SP-MoE on.
6. `kv_cache_utils`: Nemotron pattern (6 attention + 23 Mamba specs, two or four workers with parity-split ownership) -> 3 groups after `_merge_rotated_mamba_groups`; Qwen3.5 pattern (10 + 30) -> 3 groups with widths `(10, 5, 10)`; `num_blocks` equal across workers.

### 7.2 Random-init fixtures (written to `tmp_path`)

Transformers is not guaranteed to ship these architectures in the installed version, so the fixture writes `config.json` plus one `model.safetensors` with the HF tensor names directly (a helper `write_random_checkpoint(names_and_shapes, seed)`), and uses the transformers classes only if `hasattr(transformers, "NemotronHForCausalLM")` / `"Qwen3_5MoeForConditionalGeneration"`.

**NemotronH fixture** (`architectures = ["NemotronHForCausalLM"]`, `model_type = "nemotron_h"`): `hidden_size 128`, `hybrid_override_pattern "ME*M-M"` (6 layers, 3 Mamba mixers so that rotation alternates 0, 2, 0), `num_attention_heads 4`, `num_key_value_heads 2`, `head_dim 32`, `mamba_num_heads 8`, `mamba_head_dim 16` (`I = 128`), `n_groups 4` (TP 4 baseline needs `G % 4 == 0`; roles 1, 2 then satisfy `G % R == 0`), `ssm_state_size 16`, `conv_kernel 4`, `use_bias False`, `use_conv_bias True`, `mamba_chunk_size 256` (default; prompts shorter than a chunk; lower only if the SSD kernels accept it), `intermediate_size 256` (MLP), `n_routed_experts 4`, `num_experts_per_tok 2`, `moe_intermediate_size 64`, `n_shared_experts 1`, `moe_shared_expert_intermediate_size 64`, `n_group 1`, `topk_group 1`, `vocab_size 256`, `tie_word_embeddings False`, `layer_norm_epsilon 1e-5`. Tensor names per layer type (HF side, before `backbone -> model`, `A_log -> A`): `backbone.embeddings.weight`, `backbone.layers.{i}.norm.weight`, `M`: `mixer.in_proj.weight [2I+2GN+nH, H] = [392, 128]`, `mixer.conv1d.weight [I+2GN, 1, 4] = [256, 1, 4]`, `mixer.conv1d.bias [256]`, `mixer.A_log [8]`, `mixer.D [8]`, `mixer.dt_bias [8]`, `mixer.norm.weight [128]`, `mixer.out_proj.weight [128, 128]`; `*`: `mixer.{q_proj [128,128], k_proj [64,128], v_proj [64,128], o_proj [128,128]}.weight`; `E`: `mixer.gate.weight [4, 128]`, `mixer.gate.e_score_correction_bias [4]`, `mixer.experts.{e}.{up_proj [64,128], down_proj [128,64]}.weight`, `mixer.shared_experts.{up_proj [64,128], down_proj [128,64]}.weight`; `-`: `mixer.{up_proj [256,128], down_proj [128,256]}.weight`; `backbone.norm_f.weight`, `lm_head.weight [256,128]`. Draw `A_log` from `log(U(1,16))`, `dt_bias` from `log(exp(U(1e-3,0.1)) - 1)` so the scan is well conditioned; everything else `N(0, 0.02)`.

**Qwen3.5-MoE fixture** (`architectures = ["Qwen3_5MoeForConditionalGeneration"]`, `model_type = "qwen3_5_moe"`, `text_config`: `model_type "qwen3_5_moe_text"`, `hidden_size 128`, `num_hidden_layers 4`, `layer_types ["linear_attention", "linear_attention", "full_attention", "linear_attention"]` (3 GDN mixers), `num_attention_heads 4`, `num_key_value_heads 2`, `head_dim 32`, `linear_num_key_heads 4`, `linear_num_value_heads 8`, `linear_key_head_dim 32`, `linear_value_head_dim 32` (FLA chunk kernels are tuned for head dims >= 32; `key_dim 128`, `value_dim 256`), `linear_conv_kernel_dim 4`, `num_experts 4`, `num_experts_per_tok 2`, `moe_intermediate_size 64`, `shared_expert_intermediate_size 64`, `vocab_size 256`, `rms_norm_eps 1e-6`, default `rope_parameters`; `vision_config` minimal (`depth 1`, `hidden_size 32`, `num_heads 2`, `intermediate_size 64`, `out_hidden_size 128`, `patch_size 16`, `in_channels 3`, `spatial_merge_size 2`, `temporal_patch_size 2`, `num_position_embeddings 16`), image/video token ids inside the vocab). Text tensor names (HF side `model.language_model.layers.{i}.`): GDN `linear_attn.{in_proj_qkv.weight [2K+V, H] = [512,128], in_proj_z.weight [256,128], in_proj_b.weight [8,128], in_proj_a.weight [8,128], conv1d.weight [512,1,4], A_log [8], dt_bias [8], norm.weight [32], out_proj.weight [128,256]}`; attention `self_attn.{q_proj [256,128] (q + gate: total_num_heads * head_dim * 2), k_proj [64,128], v_proj [64,128], o_proj [128,128], q_norm.weight [32], k_norm.weight [32]}`; MoE `mlp.{gate.weight [4,128], shared_expert_gate.weight [1,128], shared_expert.{gate_proj,up_proj [64,128], down_proj [128,64]}.weight, experts.{e}.{gate_proj,up_proj,down_proj}.weight}`; `input_layernorm.weight`, `post_attention_layernorm.weight`; `model.language_model.embed_tokens.weight`, `model.language_model.norm.weight`, `lm_head.weight`; plus the tiny `model.visual.*` tensors (the loader rejects missing vision weights). Also copy `preprocessor_config.json`/`video_preprocessor_config.json` from the real `Qwen/Qwen3.5-35B-A3B` snapshot in the HF cache so the multimodal processor initialises; pass `limit_mm_per_prompt={"image": 0, "video": 0}` and `skip_tokenizer_init=True` with `prompt_token_ids`. If the processor cannot be constructed offline, fall back to registering the text-only `Qwen3_5MoeForCausalLM` (`stock:qwen3_5.py:380-385`, unregistered today) under a test-only architecture name; this is a fixture concern, not a design one (R10).

### 7.3 TP vs split vs rotated comparison, bf16 tolerances

For each fixture and each of TP 2 (1+1) and TP 4 (2+2):

```
baseline_a = generate(tp)                                # stock TP
baseline_b = generate(tp, max_num_batched_tokens=16)     # same TP, different chunking -> TP-vs-TP noise floor
fixed      = generate(tp, enable_sg_parallel=True, tensor_parallel_gate_size=R, tensor_parallel_ssm_size=R)
rotated    = generate(..., sg_rotate_roles=True)
```

with `SamplingParams(temperature=0, logprobs=-1, max_tokens=4, ignore_eos=True, detokenize=False)`, `logprobs_mode="raw_logits"`, `max_logprobs=-1`, two prompts `[1, 23, 41]` and `[1, 37] * 24`, `max_model_len 64`, `max_num_batched_tokens 32`, `max_num_seqs 2`. Metrics per generated position: full-vocabulary logit RMSE and max-abs (computed in fp32 on the CPU) and top-1 agreement. Criteria (calibrated, not absolute):

- `rmse(split, baseline_a) <= 3 * rmse(baseline_b, baseline_a) + 2e-3` and `maxabs(split, baseline_a) <= 3 * maxabs(baseline_b, baseline_a) + 2e-2`, for `split in {fixed, rotated}` and all positions;
- `rmse(fixed, rotated) <= rmse(baseline_b, baseline_a) + 1e-3` (the two split layouts share arithmetic up to the reduction partner and should be as close as two TP runs);
- top-1 token agreement with `baseline_a` on >= 7 of the 8 (prompt, step) pairs; a flipped argmax is reported with its logit margin so a tiny-margin flip in a random model is not mistaken for corruption.

The 3x factor and the additive floors come from the WIP's own bf16 observations (Jamba FP16 RMSE 0.0084 vs TP-vs-TP 0.0068, `wip-2026-12-21/jamba-sg-fair/README.md`) and are to be re-derived from the first green run; the test prints all three RMSEs so the thresholds can be tightened.

### 7.4 Ownership and lockstep asserts (worker extension, as `MambaCacheLayout` `sg-hybrid:80-94`)

- `ssm_layer_indices()` per rank: for the 3-mixer fixtures with rotation at TP 4 the expected placement is rank 0: `[layer of mixer 1]`, rank 1: same, rank 2: `[layers of mixers 0, 2]`, rank 3: same (Nemotron pattern `ME*M-M` -> mixers at layers 0, 3, 5: `[[3], [3], [0, 5], [0, 5]]`; Qwen pattern -> `[[1], [1], [0, 3], [0, 3]]`); fixed roles: `[[], [], all, all]`.
- `kv_cache_groups` count and `num_blocks` identical on all ranks; `reorder_batch_threshold == 1` on all ranks (the smoke test invariant).
- Gate ranks have no `MambaSpec` and their `static_forward_context` entries for mixer prefixes are `MambaMixer2Gate` / `QwenGDNGate`; SSM ranks' `MambaSpec` shapes equal `mamba2_state_shape(R, ...)` / `gated_delta_net_state_shape(R, ...)`.
- Parameter counts per rank: gate mixer params = `I*H/R + I/R + H*I/R` (Nemotron) / `V*H/R + H*V/R` (Qwen3.5); SSM mixer params as in 2.8 / 4.10 (checked with the fixture dims).

### 7.5 Graph-mode and chunked-prefill coverage (GPU, after eager passes)

- Repeat 7.3 with `enforce_eager=False` (default `FULL_AND_PIECEWISE`) and `max_num_seqs 4` so that uniform decode batches replay FULL graphs that contain the PRODUCT and SUM; compare against the eager split run with the same criteria.
- Mixed batch (one decode + one chunked prefill) is already produced by the two-prompt fixture with `max_num_batched_tokens 32`; add a third prompt of length 40 to force two prefill chunks while a decode is live.

### 7.6 Smoke and prompt-check updates (`scripts/sg/`)

- `smoke_sg.py` (`/tmp/pace-mmp/scripts/sg/smoke_sg.py`): parametrise `SG_MODEL` for `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` and `Qwen/Qwen3.5-35B-A3B`; the lockstep check (`rank_groups`) already asserts equal `kv_groups`/`num_blocks` and a non-None threshold; add `layers_owned` expectations per model (Nemotron 2+2 rotated: 11 or 12 Mamba layers + 6 attention; Qwen3.5: 15 + 10) and a `family` field in the JSON. For Qwen3.5 pass `limit_mm_per_prompt={"image":0,"video":0}` and keep `enable_expert_parallel=False`.
- `prompt_check.sh` (`/tmp/pace-mmp/scripts/sg/prompt_check.sh`): the two models are already in `MODELS`; the `split2p2`/`split2p2rot` cells currently record the allow-list rejection (`docs/prompt_check_2026-12-17.md`). After PR 4 (Nemotron) and PR 7 (Qwen3.5) they should serve; add `split1p1` (TP 2) layouts to `serve.sh` for the 1+1 cells and record `block_size` from `/metrics` to confirm the SSM-size page (the Jamba `block_size 160` side finding, agent 4 A.8).

---

## 8. Risks and open questions (ranked)

| # | risk / question | created by | mitigation |
|---|---|---|---|
| R1 | **Join numerics in bf16.** PRODUCT join rounds `y`, `silu(z)` and their product to bf16 before the norm (Mamba-2) or after the norm (GDN); stock keeps the product in fp32 (`stock:mamba_mixer2.py:112`; `stock:fla/ops/layernorm_guard.py:159-165`). May exceed the TP-vs-TP noise band on real checkpoints even if the tiny fixtures pass. | user decision to keep the PRODUCT join; `sg-hybrid:mamba_sg.py:200-207` | `SGExchange.join` gets a second implementation `join_gather` (pair all-gather of `[y \| z]`, identical byte count for a 2-rank group) after which both roles run the stock fused gated kernel; selectable by a config knob `sg_join="product"\|"gather"`; measure both on the first Nemotron run |
| R2 | **FP8 packed `in_proj` windows (Nemotron FP8 checkpoints).** `RowWindow` must narrow `weight_scale_inv` by the block factor and the stock fused loader must accept the windowed tensor; `nH = 64` rows for `dt` are not a multiple of `block_n = 128` (stock already relies on `allow_fp8_block_shape_mismatch`, `stock:linear.py:511-536`). | `stock:mamba_mixer2.py:328-340`; `stock:linear.py:740-744, 906-911` | unit test 7.1.3 with synthetic block scales; first real run on the FP8 checkpoint compares `in_proj` outputs rank-by-rank against TP |
| R3 | **FULL-graph capture of pynccl PRODUCT/SUM on pair/branch groups.** The WIP's `_reduce` pynccl path (`sg-hybrid:mamba_sg.py:140-142`) post-dates his graph-capture runs (code map 1.4 captured the `torch.distributed` variant). | `sg-hybrid:mamba_sg.py:131-147`; `sg-hybrid:parallel_state.py:1866-1884` (device communicators now on) | 7.5; fall back to `torch.distributed.all_reduce` on `device_group` under capture if pynccl misbehaves |
| R4 | **Dynamo and the new op.** `sg_join_project` must be in `_attention_ops` before `set_splitting_ops_for_v1` runs (`stock:compilation.py:1100-1180`); if a deployment overrides `splitting_ops` the op would be traced into a piece and its collectives captured piecewise. | `stock:compilation.py:747-760, 1100-1180` | H1; assert in `SGGateMixerBase.__init__` that the op is in `compilation_config.splitting_ops` when `cudagraph_mode` is piecewise |
| R5 | **Capacity halves at equal budget** (SSM rank's Mamba page is `2x` the TP page, the hybrid allocator pads the attention block to it, `stock:interface.py:895-934`); rotation merges groups (6.3) but cannot change the page. Nemotron's fp32 temporal state doubles the effect. | `stock:mamba_utils.py:162-187`; `stock:models/config.py:605-626` | report `block_size` and `num_blocks` in the smoke test; consider `--mamba-ssm-cache-dtype bfloat16` on both arms (open question, agent 4 Q8) |
| R6 | **Collective count rises** from 1 to 2 per block at 2+2/4+4 (nothing to remove in Mamba-2/GDN, agent 4 D.3); at 1+1 the count is unchanged but the payload grows (`2U/R` vs `2H`). Performance, not correctness. | structural | measure; the design is the vehicle for the placement study, not a speed claim |
| R7 | **Qwen3-Next interleaved `qkvz`** (`stock:qwen3_next.py:438`, `stock:qwen_gdn_linear_attn.py:568-592, 646-695`): a gate rank's `z` rows are `K/R` strided blocks; `RowWindow` does not express that. | DP-G2 | out of scope (registry excludes `Qwen3NextForCausalLM`); a strided-window loader is the extension if needed |
| R8 | **Sequence-parallel MoE and EP.** The default all2all backend makes `use_sequence_parallel_moe` true whenever EP is on with TP > 1 (`stock:config/parallel.py:672-684, 193`). Both target models are MoE; SG v1 therefore runs without EP. | `stock:nemotron_h.py:153, 246-260`; `stock:qwen3_next.py:427-431, 535-543` | H9 fence with an explicit message; EP+SG needs either a non-SP all2all backend or a role-aware reduce-scatter (future) |
| R9 | **`Mixer2RMSNormGated` divergence.** `SGGroupedRMSNorm` re-implements the gate-less statistic; stock changes to `Mixer2RMSNormGated` (e.g. new quant fusions) would not propagate. | `stock:mamba_mixer2.py:65-168` | keep the SG norm a thin wrapper around `rms_norm_gated` (`stock:ops/layernorm_gated.py:145-172`) and add a parity unit test against `Mixer2RMSNormGated.forward_native` with `gate = 0`-equivalent inputs |
| R10 | **Qwen3.5 fixture needs the multimodal processor** (the registered architectures are conditional-generation wrappers, `stock:registry.py:568-571`; vision weights must exist). | fixture | copy processor configs from the real snapshot; or register the text-only class under a test name |
| R11 | **Gate-rank weight filters are silent.** Skipped names are not reported; a typo in the suffix list would leave e.g. `norm.weight` unloaded on gate ranks with default-initialised ones (`torch.ones`), which only the bf16 comparison would catch. | `sg-hybrid:mamba.py:306-313` precedent | assert after load that every gate-rank parameter was touched (`loaded_params` superset check in the model's `load_weights`) |
| R12 | **Profile-run memory on SSM ranks** is higher than TP (role-sized SSD/FLA warm-ups `stock:mamba_mixer2.py:571-667`, `stock:qwen_gdn_linear_attn.py:1066-1193`; wider in-projections), and `gpu_memory_utilization` is shared by both roles; gate ranks have slack that the allocator does not use (`min_num_blocks` across workers, `sg-hybrid:kv_cache_utils.py:2207-2214`). | structural | document; a per-role budget is a placement-policy item |
| R13 | **`z_offset` hook vs upstream drift** (`stock:mamba_mixer2.py:675`) and the other H2-H7 hooks are small but live in files upstream edits often. | hooks | keep each hook one line with a default; the adapters fall back to copying the constructor if a hook is lost |
| R14 | **Chunk-size assertion on gate ranks.** `Mamba2AttentionMetadataBuilder` asserts `chunk_size` (`stock:mamba2_attn.py:127-131`) only where it is built (SSM ranks); harmless, noted so nobody adds a gate-side builder. | - | none |
| R15 | **4+4 untested on hardware.** Admission, geometry and loaders are covered by CPU tests only; the first 8-GPU run may expose NCCL-group creation order issues in `initialize_model_parallel` (`sg-hybrid:parallel_state.py:1849-1884`) that TP 4 cannot show. | user constraint | keep the CPU tests parametrised on `(8, 4)`; run on the first 8-GPU slot available |

Open questions for the user/collaborator: (Q1) is `sg_join="gather"` acceptable as the fallback if R1 triggers, given it keeps the exchange bytes equal and restores stock numerics; (Q2) should `Qwen3_5ForConditionalGeneration` (dense) be in the allow-list from the start (free); (Q3) Nemotron temporal state dtype for the comparison (fp32 default vs bf16 on both arms); (Q4) whether Falcon-H1 (`G == 1`, `mup_vector`) is wanted later, which decides whether the role-group `[T,1]` variance SUM is worth building now.

---

## 9. Ordered implementation checklist (PR-sized)

| # | PR | contents | files | est. days |
|---|---|---|---|---|
| 1 | **SG core package (phase A)** | `sg/{__init__,shards,core,registry}.py`: `ShardMap`, `RowWindow`, role loaders, `SGExchange(MambaSGExchange)` with `join/role_reduce/tail`, `make_column_proj/make_row_proj`, `SGGateMixerBase`, custom op `sg_join_project`; hooks H1, H8, H9 (fence additions), H10 (registry-driven allow-list keeping the three Mamba-1 architectures); CPU tests 7.1.1-7.1.5 | new `sg/` files; `compilation.py`, `config/parallel.py`, `config/vllm.py`, `config/model.py` | 3 |
| 2 | **Mamba-2 stock hooks** | H2-H6 on `mamba_mixer2.py` (optional `tp_size/tp_rank`, three factories, role loaders, `z_offset`, `get_state_shape` via `self.tp_size`); no behaviour change at defaults; existing Mamba-2 tests green | `mamba_mixer2.py` | 1 |
| 3 | **Mamba-2 adapter** | `sg/mamba2.py`: `MambaMixer2SG`, `MambaMixer2Gate`, `SGGroupedRMSNorm`, `make_mamba2_mixer`; norm parity unit test (R9) | new file | 2 |
| 4 | **Nemotron wiring + e2e** | `nemotron_h.py` 3.1 (mixer indices, kwarg), 3.3 (gate filter + R11 assert), 3.4 (state shape); runner pins H11; registry entry 3.5; e2e test 7.2-7.4 for NemotronH at TP 2 and TP 4 (bf16, eager); kv-group unit test 7.1.6 | `nemotron_h.py`, `gpu_model_runner.py`, tests | 3 |
| 5 | **Nemotron graphs + smoke** | 7.5 graph-mode run, R3 verification, `smoke_sg.py`/`prompt_check.sh` updates for Nemotron, capacity numbers (R5) | scripts | 1-2 |
| 6 | **GDN stock hooks** | H7 on `gdn/base.py` and `qwen_gdn_linear_attn.py` (optional `tp_size/tp_rank`, factories take them, role loaders) | 2 files | 1 |
| 7 | **GDN adapter + Qwen3.5 wiring + e2e** | `sg/gdn.py`: `QwenGDNAttentionSG`, `QwenGDNGate`, `make_gdn_mixer`; `qwen3_5.py` 5.1-5.4; `qwen3_next.py:859`; registry entry 5.5; fixture 7.2 (R10); e2e 7.3-7.4 at TP 2 and TP 4 | new file, `qwen3_5.py`, `qwen3_next.py`, tests | 3-4 |
| 8 | **Qwen3.5 graphs + smoke + FP8** | 7.5 for Qwen3.5; smoke/prompt-check cells; FP8 checkpoint load test (R2 for GDN: `in_proj_z` scales through the remap) | scripts, tests | 1-2 |
| 9 | **Optional: `join_gather` (R1)** | second join implementation behind `sg_join`; A/B on both models | `sg/core.py`, adapters' `sg_tail` | 1 |
| 10 | **Phase B reconciliation** (after the collaborator's branch lands) | move the WIP functions listed in 1.8 into `sg/core.py`; `mamba_sg.py` becomes a shim; `sg/mamba1.py` | `mamba_sg.py`, `mamba_mixer*.py` | 1-2 |

Nemotron end to end (PRs 1-5): 10-12 days; Qwen3.5 on top (PRs 6-8): 5-7 days; optional items 2-4 days.

---

## Appendix A. Dimension sheet

| | Nemotron 3 Nano 30B-A3B | Qwen3.5-35B-A3B |
|---|---|---|
| hidden `H` | 2688 | 2048 |
| layers | 52: 23 `M`, 23 `E`, 6 `*` | 40: 30 GDN, 10 attention; MoE in all 40 |
| gated axis `U` | `I = 64 x 64 = 4096` | `value_dim = 32 x 128 = 4096` |
| side shards | `B, C`: 8 groups x 128; `dt`: 64 heads | `q, k`: 16 heads x 128; `b, a`: 32 heads |
| admissible roles | R in {1, 2, 4, 8} | R in {1, 2, 4, 8, 16} |
| conv dim | `I + 2GN = 6144` | `2K + V = 8192` |
| state per seq per layer on an SSM rank (R) | `6144/R x 3 x 2 B` + `64/R x 64 x 128 x 4 B` (fp32 default) | `8192/R x 3 x 2 B` + `32/R x 128 x 128 x 2 B` |
| attention | 32 q / 2 kv heads x 128 | 16 q (+ gate) / 2 kv heads x 256 |
| checkpoint packing of the gate | chunk 0 of `in_proj [10304, H]` (rows `[0, 4096)`) | separate tensor `in_proj_z [4096, H]` (stacked shard 3 of `in_proj_qkvz`) |
| join position | after the recurrence op, before the grouped norm | after the per-head norm (SSM side) |
| per-block collectives (stock -> split) | 1 -> 1 (1+1), 2 (2+2, 4+4) | same |

## Appendix B. Line-reference index (most used)

- WIP core: `sg-hybrid:mamba_sg.py` 31-73 (`SGProjectionMethod`), 79-94 (`for_mixer`), 96-129 (`__init__`), 131-152 (`_reduce`, `reduce`), 154-187 (factories), 189-238 (`project`), 241-264 (`MambaSGInputProjection`).
- WIP mixers: `sg-hybrid:mamba_mixer.py` 79-91, 93-100, 107-117, 120-128, 142-162, 164-175, 227-228, 305-324, 484-488, 506-512; `sg-hybrid:mamba_mixer_gate.py` 12-47; `sg-hybrid:mamba_mixer_ssm.py` 8-12.
- WIP groups: `sg-hybrid:parallel_state.py` 1374-1398, 1849-1884, 2114-2157, 2166-2174.
- WIP config/runner/cache: `sg-hybrid:config/parallel.py` 124-134, 451-475; `sg-hybrid:config/model.py` 1218-1249; `sg-hybrid:config/vllm.py` 934-942; `sg-hybrid:gpu_model_runner.py` 7037-7040, 7099-7103; `sg-hybrid:kv_cache_utils.py` 2051-2080, 2146-2154, 2207-2222; `sg-hybrid:mamba_attn.py` 475-480, 669-674.
- WIP models/tests: `sg-hybrid:mamba.py` 71-98, 149-151, 277-278, 300-316; `sg-hybrid:jamba.py` 143-169, 361-392, 457-474, 634-635; `sg-hybrid:test_mamba_sg_parallel.py` 21-77, 80-108, 111-169, 172-294.
- Stock Mamba-2: `mamba_mixer2.py` 65-168, 171-228, 247-528, 530-569, 571-667, 669-727, 736-745, 786-790, 793-956, 959-1046, 1048-1071, 1074-1098; `mamba_utils.py` 162-187, 201-210, 213-234; `mamba2_attn.py` 91-174; `mamba_attn.py` 79-165.
- Stock Nemotron: `nemotron_h.py` 91-128, 131-262, 364-410, 413-487, 535-540, 543-600, 701-791, 809-812, 842-870, 967-969; `models/config.py` 605-632.
- Stock GDN: `gdn/base.py` 22-58; `qwen_gdn_linear_attn.py` 420-566, 568-644, 646-695, 697-808, 852-869, 907-965, 1066-1193, 1258-1575, 1697-1754; `gdn_attn.py` 27-166, 168-511; `layernorm.py` 169-229; `fla/ops/layernorm_guard.py` 111-168, 334-372; `ops/layernorm_gated.py` 145-172.
- Stock Qwen3.5: `qwen3_5.py` 112-197, 199-277, 280-373, 398-556; `qwen3_next.py` 102-227, 402-569, 590-727, 853-873; `models/config.py` 744-768; `qwen3_vl.py` 1692-1698.
- Stock loaders/plumbing: `linear.py` 247-295, 433-595, 625-962, 1614-1756; `parameter.py` 32-126, 129-230; `weight_utils.py` 1257-1282; `models/utils.py` 54-145, 316-394; `parallel_state.py` 130-139, 504-506, 641-668; `compilation.py` 747-760, 1100-1180; `gpu_model_runner.py` 1119-1127, 2259-2299, 5915-5990, 7325-7345, 7662-7690; `platforms/interface.py` 765-934; `kv_cache_interface.py` 698-738; `registry.py` 173-174, 176-180, 568-571; `fp8.py` 175-196; `config/parallel.py` 170, 193, 672-684; `config/model.py` 1463-1478.
