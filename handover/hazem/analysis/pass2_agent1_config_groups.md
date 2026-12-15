# Pass 2, agent 1: configuration and process groups of `hazem/switch-ssm-gate`

Trees: `/tmp/pace-vllm-hazem` = `hazem/switch-ssm-gate` (55ce7fb, detached), `/tmp/pace-vllm-base` = upstream `3034c8d38`.
Citations `path:line` are relative to the worktree root and refer to the **branch** tree unless marked "(base)"; the stock
files quoted here (`device_communicators/*`, `compilation/cuda_graph.py`, `v1/cudagraph_dispatcher.py`, `config/compilation.py`,
`v1/attention/backends/mamba*_attn.py`, `platforms/interface.py`, `v1/worker/gpu_worker.py`) are byte-identical in both trees
(checked with `diff -q`), and the branch only *adds* lines to `distributed/parallel_state.py`, so stock line numbers quoted from
the branch tree are the base's code. "(inference)" marks my reading; "(knowledge)" marks PyTorch/NCCL behaviour not verifiable
from this tree. Builds on `handover/hazem/analysis/agent_A_switch-ssm-gate.md` sections 1-2, 7.3 and 8; I do not repeat its
field table or the per-layer shard table. Role/peer maps below were recomputed with a pure-Python replica of
`MambaSGExchange.__init__` (`vllm/model_executor/layers/mamba/mamba_sg.py:38-75`) and of the group construction
(`vllm/distributed/parallel_state.py:1829-1850`); the replica reproduces the CPU test's `"GSSSSSSG"` assertion.

## Executive summary

1. **Four flags, one owner.** `--enable-sg-parallel`, `--sg-rotate-roles` (both `BooleanOptionalAction`, default off),
   `--tensor-parallel-ssm-size`, `--tensor-parallel-gate-size` (`int | None`, default `None`, pydantic `ge=1`) live on
   `ParallelConfig` (`vllm/config/parallel.py:124-131`) and are validated there (`:449-470`), in `ModelConfig`
   (`vllm/config/model.py:1222-1249`) and in `VllmConfig` (`vllm/config/vllm.py:934-942`). Five custom messages, listed verbatim
   in section 1.2. No runtime (per-step) code reads the flags: every reader runs at worker init or model construction (1.3).
2. **Admissible configurations are set by one line**, `intermediate_size % gate_size or % ssm_size` (`model.py:1245`), plus the
   stock head and vocab divisibility. For I = 5120 / 8192 that leaves 1+1, 2+2, 4+4, and at TP 3: 1+2 / 2+1 (pure Mamba only;
   Mamba-2.8B passes the vocab check at TP 3 and 6, Falcon-Mamba fails it with a bare `AssertionError`, Jamba fails the head
   check). TP 6 admits 2+4 / 4+2 for both models and 1+5 / 5+1 for Mamba-2.8B only. 6+2 / 2+6 at TP 8 are **rejected** for both
   real models (6 does not divide 5120 or 8192); they exist only in the CPU test with I = 12.
3. **Roles are a window on the TP rank circle**: rank `r` is gate in mixer `m` iff `(r - rotation) % TP < M`, with
   `rotation = m % TP` when rotating, else 0 (`mamba_sg.py:35, 43-44`). Logical role rank = `(r - rotation) % TP` (gate) or that
   minus `M` (SSM) (`parallel_state.py:2103-2121`); channel shard = `[role_rank * I/role_size, +I/role_size)`; the peer of logical
   SSM rank `s` is physical `(rotation + M + s) % TP`, the peer of logical gate rank `g` is physical `(rotation + g) % TP`
   (`mamba_sg.py:64, 71-72`). Exchanged channels = overlap of the two shard intervals.
4. **For equal role sizes the exchange partners never change** with rotation: the partner of rank `r` is always `(r + TP/2) % TP`
   (pairs (0,2),(1,3) at TP 4; (r, r+4) at TP 8). Only the *reduction* partition rotates, and for M = S it takes only TP/2 distinct
   values (rotation `r` and `r + TP/2` give the same partition with roles swapped), so half of the `mamba_branch` communicators
   built under rotation are duplicates (section 2.4).
5. **Ownership over depth**: with rotation every rank is SSM in `L * S / TP` layers when TP divides L: 32 of 64 for 1+1, 2+2,
   4+4; 48 / 16 for 2+6 / 6+2. Jamba-v0.1's 28 Mamba mixers (layer index among Mamba layers, `jamba.py:342-349`) split 14/14 at
   TP 2 and 4 but unevenly at TP 8 (SSM layer counts 12 to 16 per rank, 4+4). Mamba's rotation key is the decoder-layer index
   (`mamba.py:141`); Jamba's is the Mamba-mixer index.
6. **Communicators**: one `GroupCoordinator` per rotation value (TP of them when rotating, else 1), each holding a gate list and
   an SSM list per TP group, built only when TP > 2, with `use_device_communicator=False` and `group_name="mamba_branch"`
   (`parallel_state.py:1829-1850`). The constructor is a world-collective loop of `torch.distributed.new_group` (NCCL + gloo
   per list, `:435-452`), so with rotation at TP 8 each process creates 16 NCCL + 16 gloo process groups and belongs to 8 + 8
   (plus singleton groups for 1-rank roles that are never used). NCCL comms are lazily initialized at first use (default PG is
   not device-bound, `:1664-1670`), i.e. during the profile run. Destroyed first in `destroy_model_parallel` (`:2131-2133`).
7. **Why `use_device_communicator=False` (what the code does)**: the coordinator's `all_reduce`/`all_gather` require a device
   communicator (`:665-667`), so the branch groups are usable only through `.device_group` with raw `torch.distributed`, which is
   exactly how they are used. A device communicator would have added one pynccl NCCL comm per group (`cuda_communicator.py:84-91`)
   and nothing else: custom all-reduce / symm-mem are only enabled when `"tp"` is in the group name (`:48-52`), and
   `"mamba_branch"` does not contain it (lineage B's `mamba_branch_tp` would have). (inference) Expedience plus resource economy;
   the price is that the 2-rank role reductions cannot use the one-shot custom all-reduce, which *is* eligible for world size 2
   (`custom_all_reduce.py:230-243`).
8. **Exact collective paths**: `x_proj` reduce = `torch.distributed.all_reduce(in-place SUM, group=branch.device_group)`
   (`mamba_mixer.py:236-237` -> `mamba_sg.py:77-79`), skipped at role size 1; the exchange =
   `torch.distributed.all_to_all_single(..., group=get_tp_group().device_group)` (`mamba_sg.py:45, 113-119`), i.e. the TP
   coordinator's **torch ProcessGroupNCCL**, not the pynccl comm or custom AR that every stock TP collective in the same forward
   uses (`cuda_communicator.py:273-339`); the `out_proj` reduce = the same branch all-reduce (`mamba_sg.py:137`). Three NCCL
   communicator families are therefore live in one forward: pynccl-TP (embedding, LM head, Jamba attention/MoE), torch-TP
   (exchange), torch-branch (reductions).
9. **CUDA graphs**: `vllm::mamba_mixer` is a splitting op (`config/compilation.py:747-754, 1113-1122`), so in PIECEWISE mode (mixed
   and prefill batches) the whole mixer, collectives included, runs **eagerly between graph pieces**; in FULL mode (uniform decode
   batches) the mixer and its three collectives are **captured** inside `CUDAGraphWrapper` (`compilation/cuda_graph.py:313-319`);
   with `enforce_eager` nothing is captured. Raw `torch.distributed` NCCL collectives are capturable (knowledge: ProcessGroupNCCL
   is graph-aware), vLLM relies on that on ROCm's hot path (`cuda_communicator.py:357-362`) and in DCP's `dist.all_to_all_single`
   (`v1/attention/ops/dcp_alltoall.py:451-457`), and Hazem's Nov 29-30 runs captured 1+1 and 2+2 graphs successfully
   (agent D report lines 16, 18, 210). So: captured, not skipped, and safe under the conditions in 4.5.
10. **The UNIFORM_BATCH pin** (`gpu_model_runner.py:7037-7040`) forces every rank, including spec-less gate ranks whose
    `attention_backends` would otherwise yield `ALWAYS`, through the same `resolve_cudagraph_mode_and_sizes` downgrade
    (`compilation.py:1338-1362`) so that `cudagraph_keys`, capture descriptors, dispatch mode and `num_tokens_padded` are
    identical on all TP ranks. Without it a pure-Mamba gate rank would capture mixed-batch FULL graphs that SSM ranks never
    capture, issuing an all-to-all with no partner: a deadlock during `capture_model` (inference). It also means the exchange is
    never captured for prefill/mixed steps on any rank.
11. **Padding is the hidden invariant.** `all_to_all_single` needs identical `T_pad = output.shape[0]` on both sides; it is
    identical because all TP workers see the same `SchedulerOutput`, the same config, the same dispatcher keys (item 10), and the
    same reorder threshold (`gpu_model_runner.py:7099-7103`). At FULL-decode capture `num_actual_tokens == T_pad` (decode-only
    metadata with padded `num_reqs`, `mamba_attn.py:166-183, 378`), so the `F.pad` branch is not baked into graphs.
12. **Uneven roles (3+1 on 5120) need more than lifting the check**: uniform `width = I // role_size` (`mamba_sg.py:58-63`),
    `divide()` asserts in `ColumnParallelLinear`/`RowParallelLinear`, the `tp_rank * width` loaders, `get_state_shape`, and the
    single scheduler page size from `get_mamba_state_shape_from_config(tp_world_size=ssm_size)` (`mamba.py:277`,
    `platforms/interface.py:858-862`) all assume equal shards. Zero-padding I to a multiple of lcm(S, M) is the cheaper route
    (section 5).
13. **Other schedules** are cheap at this layer as long as they are a per-mixer value in `[0, TP)`: only `for_mixer`
    (`mamba_sg.py:35`) and the `rotations` count (`parallel_state.py:1832`) change, and communicators could be keyed by partition
    instead of rotation. Fixed-gate "SSM-only" rotation needs no new groups but balances nothing; per-phase role switching is
    impossible without replicating both roles' weights and state.
14. **Group-rank bookkeeping is benign**: branch-group `rank_in_group` is in sorted physical order (code comment
    `parallel_state.py:1836-1837`) and differs from the logical role rank used for shards, but only `all_reduce` is ever issued
    on these groups, so the order never matters.
15. **Validation gaps visible at this layer**: TP 3 / 6 are admitted for pure Mamba without any check of the vocab or of
    custom-all-reduce world-size support (CA silently disabled for TP 3, `custom_all_reduce.py:105-112`); rotation with
    `TP == 2` is accepted but builds no groups (harmless); the `mamba_branch` groups are not entered in `graph_capture()`
    (`parallel_state.py:1462`), which would matter only if they ever got a custom-AR communicator.

---

## 1. Flag -> config -> group propagation

### 1.1 Fields, CLI forms, defaults

| field (`ParallelConfig`) | type / default | CLI (generated by `get_kwargs`) | mirrored |
|---|---|---|---|
| `enable_sg_parallel` | `bool = False` (`vllm/config/parallel.py:124-125`) | `--enable-sg-parallel` / `--no-enable-sg-parallel` (`argparse.BooleanOptionalAction`, `vllm/engine/arg_utils.py:345-346`, added at `:1018-1020`) | `EngineArgs.enable_sg_parallel` (`:474`), passed at `:2114` |
| `sg_rotate_roles` | `bool = False` (`:126-127`) | `--sg-rotate-roles` / `--no-sg-rotate-roles` (`:1021-1023`) | `:475`, `:2115` |
| `tensor_parallel_ssm_size` | `int \| None = Field(default=None, ge=1)` (`:128-129`) | `--tensor-parallel-ssm-size <int>` (`type=optional_type(int)`, `:356-370, 396-397`; `:1024-1026`) | `:476`, `:2116` |
| `tensor_parallel_gate_size` | `int \| None = Field(default=None, ge=1)` (`:130-131`) | `--tensor-parallel-gate-size <int>` (`:1027-1030`) | `:477`, `:2117` |

Help strings are the field docstrings ("Run the Mamba-1 SSM and gate on separate tensor-parallel ranks.", "Shift the gate
ranks by one tensor-parallel rank per Mamba mixer.", "Requested number of tensor-parallel ranks for the Mamba SSM/gate.").
`ParallelConfig` is a pydantic dataclass (`@config`, `parallel.py:116`; `vllm/config/utils.py:20, 74`), so `ge=1` is enforced
at construction with pydantic's standard "Input should be greater than or equal to 1" `ValidationError` (knowledge of pydantic),
and `0` cannot be used to mean "gate-only" as lineage B allowed (agent B report).

### 1.2 Validation chain, in execution order, with exact messages

1. `ParallelConfig._validate_parallel_config` (`model_validator(mode="after")`, `parallel.py:448-470`), runs when
   `EngineArgs.create_engine_config` constructs `ParallelConfig(...)` (`arg_utils.py:2111-2117`):
   - `"--sg-rotate-roles requires --enable-sg-parallel."` (`:452-453`)
   - `"--enable-sg-parallel requires both --tensor-parallel-ssm-size and --tensor-parallel-gate-size."` (`:455-459`)
   - `"--tensor-parallel-ssm-size and --tensor-parallel-gate-size must add up to --tensor-parallel-size ({tp})."` (`:460-465`)
   - `"--tensor-parallel-ssm-size and --tensor-parallel-gate-size require --enable-sg-parallel."` (`:466-470`, SG off but a size set)
   Nothing here depends on the model. No even-TP, no equal-size, no power-of-two rule.
2. `VllmConfig.__post_init__` -> `ModelConfig.verify_with_parallel_config` (`vllm/config/vllm.py:929`; `vllm/config/model.py:1222-1249`):
   - `"Mamba SSM-gate parallelism requires a native Mamba-1 or Jamba causal language model."` unless `architectures[0]` is
     `MambaForCausalLM` / `FalconMambaForCausalLM` / `JambaForCausalLM` and `model_impl != "transformers"` (`:1223-1236`).
   - `intermediate_size = mamba_expand * hidden_size` (Jamba) else `hf_config.intermediate_size` (`:1237-1241`);
     `"Mamba's intermediate size must be divisible by both the SSM and gate tensor-parallel sizes."` (`:1245-1249`).
   - then the **stock** check `"Total number of attention heads ({n}) must be divisible by tensor parallel size ({tp})."`
     (`:1251-1258`); pure Mamba reports 0 heads, so it never fires there (agent A 1.2).
3. `VllmConfig.__post_init__` SG fence (`vllm.py:934-942`): `"Mamba SSM-gate parallelism requires the V1 model runner with LoRA and
   speculative decoding disabled."` if `lora_config`, `speculative_config` or `use_v2_model_runner`.
4. Worker init (`vllm/v1/worker/gpu_worker.py:1342-1364`): `set_custom_all_reduce(not disable_custom_all_reduce)` ->
   `init_distributed_environment` -> `ensure_model_parallel_initialized` -> `initialize_model_parallel`
   (`parallel_state.py:2013-2019`), which reads `parallel_config` from `get_current_vllm_config()` (`:1763-1766`) and builds the
   branch groups (`:1829-1850`): `assert gate_size is not None`, `assert not _MAMBA_BRANCH_GROUPS` (double init guard).
5. Model construction (inside `set_current_vllm_config`): `MambaSGExchange.for_mixer` -> helpers in `parallel_state.py` that read
   the *current* config again: `RuntimeError("Mamba SSM-gate parallelism requires --enable-sg-parallel.")` (`:2088, :2099`),
   `RuntimeError(f"Tensor-parallel rank {tp_rank} is outside the Mamba gate.")` / `"... outside the Mamba SSM."` (`:2109, :2119`),
   `assert _MAMBA_BRANCH_GROUPS, "Mamba branch groups are not initialized"` (`:1377`, only reached when a role size > 1 at TP > 2,
   `mamba_sg.py:53-55`).
6. Stock construction-time asserts that SG does **not** pre-empt: `divide()` in `VocabParallelEmbedding`
   (`vllm/model_executor/layers/vocab_parallel_embedding.py:100-103`, `vllm/distributed/utils.py:53-64`:
   `AssertionError("{n} is not divisible by {tp}")`) for odd TP with a vocab whose 64-padded size is not divisible by TP, and the
   `divide(output_size, tp_size)` asserts in the linear layers for the role shards (which the `model.py` check makes unreachable).

### 1.3 Who reads the config, and when

| reader | when | what |
|---|---|---|
| `initialize_model_parallel` (`parallel_state.py:1829-1850`) | worker init | `enable_sg_parallel`, `tensor_parallel_gate_size`, `sg_rotate_roles` -> number and membership of branch groups |
| `get_tensor_model_parallel_{gate,ssm}_size/_rank` (`:2081-2121`) | model construction only (cached into `MambaSGExchange`) | sizes, role rank |
| `MambaSGExchange.for_mixer` (`mamba_sg.py:28-36`) via `mamba.py:149-151`, `jamba.py:354-360` | model construction | `enable_sg_parallel` (None when off), `sg_rotate_roles` -> `rotation` |
| `MambaForCausalLM.__init__` (`mamba.py:213-220`) | model construction | one `logger.info_once("Mamba SSM-gate mixer routing TP=%d, SSM=%s, gate=%s")`; Jamba logs nothing |
| `get_mamba_state_shape_from_config` (`mamba.py:269-282`, `jamba.py:598-612`) | platform page-size planning (`platforms/interface.py:858-862`) and runner spec | `tensor_parallel_ssm_size or tensor_parallel_size` |
| `GPUModelRunner._check_and_update_cudagraph_mode` (`gpu_model_runner.py:7037-7040`) | after KV-cache config, before capture | `enable_sg_parallel` -> `UNIFORM_BATCH` floor |
| `GPUModelRunner.calculate_reorder_batch_threshold` (`:7099-7103`) | after attention groups init | `enable_sg_parallel` -> append threshold 1 |
| `kernel_warmup` (`vllm/model_executor/warmup/kernel_warmup.py:134-143`) | startup | `enable_sg_parallel` -> skip FlashInfer mixed warm-up |

Nothing on the per-step path consults the flags; the forward reads only the cached `MambaSGExchange` attributes
(`is_gate`, `tp_size`, `tp_rank`, `branch_group`, `exchange_group`, `split_sizes`, `peer_order_shift`, `uneven`).

### 1.4 Admissible configurations for the real models

Divisibility (`model.py:1245`) for I = 5120 (Mamba-2.8B) / 8192 (Falcon-Mamba-7B, Jamba-v0.1; model sizes from memory,
verify against the HF configs):

| TP | I = 5120 | I = 8192 | other gates |
|---|---|---|---|
| 2 | 1+1 | 1+1 | none |
| 3 | 1+2, 2+1 | 1+2, 2+1 | heads: Jamba (32 heads) rejected; vocab: Mamba-2.8B 50280 -> padded 50304 divisible by 3 (passes); Falcon-Mamba 65024 not divisible by 3 -> `AssertionError` in the embedding |
| 4 | 2+2 | 2+2 | 1+3 / 3+1 rejected |
| 6 | 1+5, 2+4, 4+2, 5+1 | 2+4, 4+2 | Jamba heads rejected; Falcon-Mamba vocab 65024 not divisible by 6 -> assertion |
| 8 | 4+4 | 4+4 | 2+6, 6+2, 3+5, 5+3, 1+7, 7+1 rejected |

The peer-map arithmetic itself silently needs the same divisibility: with `width = I // role_size` a non-dividing role size would
drop `I - width * role_size` tail channels and mis-size the roll (my replica shows garbage `peer_order_shift` values for 6+2 at
I = 5120), so the `model.py` check is load-bearing for `mamba_sg.py`, not only for the linear layers.

---

## 2. Role assignment and rotation math

### 2.1 Formulas (what the code does)

For TP ranks `0..TP-1`, gate size `M`, SSM size `S = TP - M`, mixer `m`, `rotation = m % TP` if `sg_rotate_roles` else 0
(`mamba_sg.py:35, 43`):

- `offset(r) = (r - rotation) % TP`; **gate iff `offset < M`** (`mamba_sg.py:44`; `parallel_state.py:2106-2108`). Gate ranks come
  first in logical order (same convention as July; opposite of `sg_one_collective_design.md` section 4).
- logical role rank: gate `g = offset`, SSM `s = offset - M` (`parallel_state.py:2110, 2120`).
- channel shard: `[role_rank * I/role_size, (role_rank + 1) * I/role_size)` (`mamba_sg.py:58-60`).
- physical peer of logical SSM rank `s`, as seen from a gate rank: `(rotation + M + s) % TP`; physical peer of logical gate rank
  `g`, as seen from an SSM rank: `(rotation + g) % TP` (`first_peer = rotation + (M if is_gate else 0)`, `peer % tp_size`,
  `mamba_sg.py:64, 71-72`).
- channels exchanged with that peer = `|[start, end) ∩ [p * I/peer_size, (p+1) * I/peer_size)|` (`:68-70`), stored at the
  **physical** index of `split_sizes` (`:72`) because `all_to_all_single` orders chunks by physical rank.
- `peer_order_shift = (sum of channels for peers whose index wrapped past TP) % width` (`:73-75`): the wrapped peers hold the
  logically *last* channels but come *first* in physical order, so the send buffer is rolled by that amount (`:107-111`) and the
  product rolled back (`:121-122`). When all or none of a rank's peers wrap the shift is 0 (a full-width roll is the identity).
- branch groups for rotation `k`: `rotated = ranks[k:] + ranks[:k]`; gate list `sorted(rotated[:M])`, SSM list
  `sorted(rotated[M:])` (`parallel_state.py:1838-1842`), for every TP group in `group_ranks` (so DP/PP replicas get their own).

Equal role sizes make the peer map degenerate in a useful way: `peer_width = width`, the shard of logical gate `g` coincides with
the shard of logical SSM `s = g`, and physical partner = `(r + TP/2) % TP` regardless of rotation.

### 2.2 Worked maps

Notation: `g_i`/`s_i` logical role ranks; "chan" in units of I; "->p" the physical peer(s) with channel counts; `shift` =
`peer_order_shift`. Role string lists ranks 0..TP-1.

**TP = 2, 1+1 (the Mamba e2e test).** No branch groups (`TP > 2` is false, `parallel_state.py:1829`); `branch_group = None` on
both ranks (`mamba_sg.py:53-55`).

| rotation | roles | rank 0 | rank 1 |
|---|---|---|---|
| 0 (and fixed) | GS | g_0 [0, I) -> 1 (I), `split=[0, I]` | s_0 [0, I) -> 0 (I), `split=[I, 0]` |
| 1 | SG | s_0 [0, I) -> 1 | g_0 [0, I) -> 0 |

Rotating: even mixers have rank 1 as SSM, odd mixers rank 0.

**TP = 4, 2+2 (the Jamba e2e test).** Width I/2 for both roles.

| rotation | roles | rank 0 | rank 1 | rank 2 | rank 3 | gate list / SSM list |
|---|---|---|---|---|---|---|
| 0 (fixed) | GGSS | g_0 [0, I/2) -> 2 | g_1 [I/2, I) -> 3 | s_0 [0, I/2) -> 0 | s_1 [I/2, I) -> 1 | [0,1] / [2,3] |
| 1 | SGGS | s_1 [I/2, I) -> 2 | g_0 [0, I/2) -> 3 | g_1 [I/2, I) -> 0 | s_0 [0, I/2) -> 1 | [1,2] / [0,3] |
| 2 | SSGG | s_0 [0, I/2) -> 2 | s_1 [I/2, I) -> 3 | g_0 [0, I/2) -> 0 | g_1 [I/2, I) -> 1 | [2,3] / [0,1] |
| 3 | GSSG | g_1 [I/2, I) -> 2 | s_0 [0, I/2) -> 3 | s_1 [I/2, I) -> 0 | g_0 [0, I/2) -> 1 | [0,3] / [1,2] |

All shifts 0. Exchange pairs are (0,2) and (1,3) at every rotation; reduction pairs alternate {01|23} (even rotations) and
{12|03} (odd). This matches the e2e assertion `ssm_layer_indices == [[2], [], [0], [0, 2]]` for mixers 0 (rotation 0) and 1
(rotation 1) on decoder layers 0 and 2 (`tests/v1/e2e/general/test_mamba_sg_parallel.py:240-246`).

**TP = 8, 4+4.** Width I/4. Rotation 0: `GGGGSSSS`, rank `i < 4` = g_i [i/4, (i+1)/4) -> i+4, rank `i >= 4` = s_{i-4} -> i-4.
Rotation 1: `SGGGGSSS`: rank 0 = s_3 [3I/4, I) -> 4; ranks 1..4 = g_0..g_3 -> 5, 6, 7, 0; ranks 5, 6, 7 = s_0..s_2 -> 1, 2, 3.
Rotation 4: `SSSSGGGG` (roles of rotation 0 swapped). Exchange partner is always `(r + 4) % 8`; reduction partitions take 4 distinct
values: {0123|4567} (rotations 0, 4), {1234|0567} (1, 5), {2345|0167} (2, 6), {3456|0127} (3, 7). All shifts 0.

**TP = 8, 6+2** (in units `u = I/6`; requires `6 | I`, so **rejected for 5120 and 8192**; the CPU test uses I = 12, `u = 2`).
Gate width `u`, SSM width `3u`.

| rotation | roles | gate ranks | SSM ranks |
|---|---|---|---|
| 0 | GGGGGGSS | rank g (0..5) = g_g [g u, (g+1) u): g_0..g_2 -> 6, g_3..g_5 -> 7 (u each) | 6 = s_0 [0, 3u) -> 0, 1, 2 (u each); 7 = s_1 [3u, 6u) -> 3, 4, 5 |
| 1 | SGGGGGGS | ranks 1..6 = g_0..g_5: g_0..g_2 -> 7; g_3..g_5 -> 0 (wrapped peer, single peer so shift 0) | 0 = s_1 [3u, 6u) -> 4, 5, 6; 7 = s_0 [0, 3u) -> 1, 2, 3 |
| 7 | GGGGGSSG | 7 = g_0 [0, u) -> 5; 0..4 = g_1..g_5: g_1, g_2 -> 5; g_3..g_5 -> 6 | 5 = s_0 [0, 3u) -> 7 (u, channels [0,u)), 0 (u), 1 (u), **shift 2u** (blocks for physical 0 and 1 are moved ahead of the block for 7); 6 = s_1 [3u, 6u) -> 2, 3, 4 (all wrapped: shift 3u % 3u = 0) |

**TP = 8, 2+6** (same units; same rejection for the real models). Gate width `3u`, SSM width `u`.

| rotation | roles | gate ranks | SSM ranks |
|---|---|---|---|
| 0 | GGSSSSSS | 0 = g_0 [0, 3u) -> 2, 3, 4; 1 = g_1 [3u, 6u) -> 5, 6, 7 | rank 2+s = s_s [s u, (s+1) u) -> 0 (s < 3) or 1 |
| 1 | SGGSSSSS | 1 = g_0 [0, 3u) -> 3, 4, 5; 2 = g_1 [3u, 6u) -> 6, 7, 0 (0 wrapped: **shift u**, block [5u, 6u) first) | 0 = s_5 [5u, 6u) -> 2; ranks 3..7 = s_0..s_4 -> 1 (s_0..s_2) or 2 (s_3, s_4) |
| 7 | GSSSSSSG | 7 = g_0 [0, 3u) -> 1, 2, 3; 0 = g_1 [3u, 6u) -> 4, 5, 6 (all wrapped: shift 0) | ranks 1..6 = s_0..s_5 -> 7 (s_0..s_2) or 0 (s_3..s_5) |

This is the CPU test's `"GSSSSSSG"` case (`test_mamba_sg_parallel.py:68-69`).

**TP = 3, 1+2** (admitted for pure Mamba; gate holds all I, SSM shards I/2). Branch groups: gate singleton lists `[0]`, `[1]`,
`[2]` (NCCL groups are created but unused since `tp_size > 1` is false for the gate) and SSM pairs `[1,2]`, `[0,2]`, `[0,1]`.

| rotation | roles | gate | SSM |
|---|---|---|---|
| 0 | GSS | 0 [0, I) -> 1 (I/2), 2 (I/2), `split=[0, I/2, I/2]` | 1 = s_0 [0, I/2) -> 0; 2 = s_1 [I/2, I) -> 0 |
| 1 | SGS | 1 [0, I) -> 2 (s_0, [0, I/2)), 0 (s_1, [I/2, I), wrapped) -> **shift I/2** so the upper half is sent first (physical 0 before 2) | 0 = s_1 [I/2, I) -> 1; 2 = s_0 [0, I/2) -> 1 |
| 2 | SSG | 2 [0, I) -> 0 (s_0), 1 (s_1); shift 0 | 0 = s_0 -> 2; 1 = s_1 -> 2 |

**TP = 3, 2+1**: mirror image (rotation 0 `GGS`: rank 2 SSM [0, I) -> 0 ([0, I/2)), 1 ([I/2, I)); rotation 1 `SGG`: rank 0 SSM -> 1
(g_0), 2 (g_1); rotation 2 `GSG`: rank 1 SSM -> 2 (g_0 [0, I/2)), 0 (g_1 [I/2, I), wrapped), shift I/2).

**TP = 6, 2+4** (admitted for both models; gate width I/2, SSM width I/4). Rotation 0 `GGSSSS`: 0 = g_0 -> 2, 3 (I/4 each); 1 = g_1
-> 4, 5; ranks 2..5 = s_0..s_3 -> 0 (s_0, s_1) or 1. Rotation 1 `SGGSSS`: 0 = s_3 [3I/4, I) -> 2; 1 = g_0 -> 3, 4; 2 = g_1 -> 5
(s_2), 0 (s_3, wrapped) with shift I/4; ranks 3, 4, 5 = s_0, s_1, s_2. Six distinct partitions. **TP = 6, 1+5** (Mamba-2.8B only,
width I/5 = 1024): the gate rank exchanges I/5 with each of the five SSM ranks; each SSM rank has one peer.

### 2.3 Ownership over depth

`rotation = m % TP`, so over L mixers rank `r` is SSM in the mixers with `(r - m) % TP >= M`. Counts per rank
(`[SSM layers, gate layers]`, computed):

| model / layout | per-rank SSM layers | per-rank gate layers |
|---|---|---|
| Mamba 64 layers, 1+1 (TP 2) | 32 each | 32 |
| Mamba 64, 2+2 (TP 4) | 32 each | 32 |
| Mamba 64, 4+4 (TP 8) | 32 each | 32 |
| Mamba 64, 6+2 / 2+6 (TP 8; inadmissible for real I) | 16 / 48 each | 48 / 16 |
| Mamba 64, 1+2 (TP 3) | 42, 43, 43 | 22, 21, 21 |
| Mamba 64, 2+1 (TP 3) | 21, 21, 22 | 43, 43, 42 |
| Mamba 64, 2+4 (TP 6) | 43, 42, 42, 42, 43, 44 | 21, 22, 22, 22, 21, 20 |
| Jamba-v0.1, 28 Mamba mixers, 1+1 / 2+2 | 14 each | 14 |
| Jamba-v0.1, 4+4 (TP 8) | 15, 14, 13, 12, 13, 14, 15, 16 | 13, 14, 15, 16, 15, 14, 13, 12 |

(Jamba-v0.1: 32 layers, attention at layers 4, 12, 20, 28, hence 28 Mamba mixers indexed 0..27 by `jamba.py:342-349`; layer
structure from memory.) Balance is exact only when TP divides the mixer count. Consequences at this layer: with rotation at
2+2 every rank holds 32 layers of SSM state and weights instead of 64 (SSM ranks) or 0 (gate ranks); the scheduler's block budget
is the minimum over workers (agent A 7.2), which is why rotation doubled the no-preemption concurrency in Hazem's capacity run
(agent D, line 18). Rotation does not change the per-layer critical path (agent A 8).

### 2.4 Communicator partitions per rotation

Because the branch lists are sorted physical members, rotations `k` and `k + TP/2` yield the same partition when `M = S` (roles
swapped). Distinct partitions: 1+1: 0 groups built; 2+2: 2 of 4; 4+4: 4 of 8; every uneven split: TP of TP. The code builds one
coordinator per rotation regardless (`parallel_state.py:1832-1850`), so for even splits half of the NCCL/gloo process groups are
duplicates of another rotation's. Keying `_MAMBA_BRANCH_GROUPS` by `frozenset(partition)` would halve them without touching the
callers (only `get_mamba_branch_group(rotation)` at `:1376-1378` would map rotation -> partition).

---

## 3. The `mamba_branch` communicators and the collective code paths

### 3.1 Construction, count, lifecycle (what it does)

- Built in `initialize_model_parallel` right after `_TP`, only if `enable_sg_parallel and tensor_model_parallel_size > 2`
  (`parallel_state.py:1829`); `rotations = TP if sg_rotate_roles else 1` (`:1832`); for each rotation one
  `init_model_parallel_group(branch_groups, local_rank, backend, group_name="mamba_branch", use_device_communicator=False)`
  (`:1843-1850`), where `branch_groups` has two lists per TP group (`:1838-1842`) and `backend` is the world group's backend
  ("nccl" on CUDA, `:1783-1785`).
- `GroupCoordinator.__init__` (`:387-512`): `_get_unique_name("mamba_branch")` -> `"mamba_branch:0"`, `"mamba_branch:1"`, ...
  (`:396`); for **every** list it calls `torch.distributed.new_group(ranks, backend=nccl, timeout)` and a gloo twin
  (`:435-447`), which are world-collective calls, and keeps the pair containing its own rank (`:448-452`):
  `world_size = len(ranks)` (= M or S), `rank_in_group = ranks.index(self.rank)` in sorted physical order. With
  `use_device_communicator=False` no `CudaCommunicator` is created (`:481-492`); no message-queue broadcaster (`:496-499`).
  The default split-group path is off (`VLLM_DISTRIBUTED_USE_SPLIT_GROUP` default 0, `vllm/envs.py:911-913`), so the legacy
  `new_group` loop is what runs.
- Count: per rotation, `2 * (#TP groups)` NCCL + the same number of gloo process groups are created by every process; each
  process is a member of exactly one NCCL + one gloo per rotation. Rotating at TP 8 with DP = PP = 1: 16 NCCL + 16 gloo groups
  created, 8 + 8 joined per rank. Singleton lists (role size 1 at TP 3, 1+5, ...) still create 1-rank process groups that the
  mixer never uses (`branch_group = None` when `tp_size == 1`, `mamba_sg.py:53-55`).
- NCCL resources: the default PG is initialized without `device_id` (`:1664-1670`), so each torch NCCL subgroup's communicator
  is created lazily at its first collective (knowledge: PyTorch eager-inits subgroups only when the default PG is device-bound).
  First use is the profile run: `MambaMixer.forward_impl` with `attn_metadata is None` calls `project` on all ranks
  (`mamba_mixer.py:325-331`), which issues the exchange on the TP torch PG and the role all-reduce on every rotation's branch
  group that the model touches. Every captured graph later reuses already-initialized communicators.
- Teardown: `destroy_model_parallel` destroys the branch coordinators first, then clears the list (`:2131-2133`);
  `GroupCoordinator.destroy` calls `destroy_process_group` on device and cpu groups (`:1204-1211`).
- Access: `get_mamba_branch_group(rotation)` returns `_MAMBA_BRANCH_GROUPS[rotation % len(...)]` (`:1376-1378`); with rotation
  off the list has one entry and the exchange always passes 0 anyway.

### 3.2 Cost

- Memory/handles: per extra NCCL communicator NCCL allocates its own transport buffers (default `NCCL_BUFFSIZE` 4 MiB per
  channel per peer, plus proxy state; typically tens of MB per communicator on a PCIe box, knowledge/inference, not measured),
  one internal CUDA stream per PG per device, and a watchdog entry; gloo groups cost sockets/threads. With rotation at TP 4 the
  branch family adds 4 NCCL comms per rank (2 would suffice, section 2.4); at TP 8 4+4 it adds 8 (4 would suffice).
- Time: `new_group` is collective and serial; `2 * rotations * (#TP groups)` of them per backend at startup.
- Nothing is allocated per layer: all mixers of a rotation share the coordinator.

### 3.3 `use_device_communicator=False`: what it does and what it is for

What it does: the coordinator's collective methods are unusable (`all_reduce` -> `_all_reduce_out_place` raises
`ValueError("No device communicator found")`, `:665-667`; same for `all_gather`, `all_gatherv`, `:686-699`), so the only way to
communicate on these groups is `torch.distributed.*` on `.device_group`, which is what `mamba_sg.py` does (`:79, :118`). The
world group is built the same way (`init_world_group`, `:1286-1295`), so there is precedent.

What a device communicator would have added (`cuda_communicator.py:29-107`): a `PyNcclCommunicator` (its own `ncclCommInitRank`
over the gloo cpu group, `pynccl.py:79-81, 136-139`; one more NCCL comm per group) and, **only if `"tp"` is in `unique_name`**
(`cuda_communicator.py:48-52`), custom all-reduce / symm-mem / FlashInfer all-reduce. `"mamba_branch:k"` does not contain `"tp"`,
so with the device communicator on, `GroupCoordinator.all_reduce` would have gone pynccl -> and pynccl is not faster than
torch NCCL for the same comm. Lineage B's `mamba_branch_tp` name (agent B report, line 71) *would* have enabled custom AR, and
for 2-rank groups `should_custom_ar` is true for inputs under 8 MiB (`custom_all_reduce.py:230-243`: `world_size == 2 or
fully_connected`), which is exactly the `x_proj` (`[T, R+2N]`) and `out_proj` (`[T, H]`) reductions.

What it is for (inference): fewer NCCL communicators and simpler code, at the price of giving up the one fast path that would
have applied (custom AR in 2-rank role groups) and of bypassing vLLM's dispatch chain entirely. Enabling it would also require
entering the branch groups' `ca_comm.capture()` contexts in `graph_capture()` (`parallel_state.py:1437-1464` wraps only TP and
PP) so that graph buffers get registered (`custom_all_reduce.py:197-209`).

### 3.4 Exact code path of each SG collective

| collective | call chain | group object | implementation | not taken |
|---|---|---|---|---|
| `x_proj` reduction (SSM ranks, once per present sub-batch) | `MambaMixer._ssm_transform` (`mamba_mixer.py:236-237`) -> `MambaSGExchange.reduce` (`mamba_sg.py:77-79`) | `self.branch_group = get_mamba_branch_group(rotation).device_group` (`:53-55`), a `ProcessGroupNCCL` from `new_group` (`parallel_state.py:435-439`); `None` -> no-op at role size 1 | `torch.distributed.all_reduce(value, group=...)`, in place, SUM, synchronous enqueue on the current stream | `torch.ops.vllm.all_reduce` custom op (`parallel_state.py:130-135, 659-663`), `CudaCommunicator.all_reduce` chain (`cuda_communicator.py:273-339`), pynccl, custom AR, symm-mem |
| exchange (all ranks, once per mixer) | `MambaSGExchange.project` (`mamba_sg.py:113-119`) | `self.exchange_group = get_tp_group().device_group` (`:45`): the **TP coordinator's torch ProcessGroupNCCL** (`parallel_state.py:1821-1826` -> ctor `:435-439`) | `torch.distributed.all_to_all_single(recv, send, output_split_sizes=split_sizes, input_split_sizes=split_sizes, group=...)`; chunks along dim 0 (channels) of `[I/role, T_pad]`; zero-size chunks to non-peers | pynccl (has no all-to-all; would need grouped send/recv, `pynccl.py:402-432`), `GroupCoordinator` (has no all-to-all for non-EP groups), the EP `all2all_manager` |
| `out_proj` reduction (all ranks with role size > 1) | `project` (`mamba_sg.py:137`) -> `reduce` | same branch group as `x_proj` | same `torch.distributed.all_reduce` | same |

Stock TP collectives in the same forward (embedding, LM head, Jamba attention `o_proj` and MoE) go through
`GroupCoordinator.all_reduce` -> `torch.ops.vllm.all_reduce` (when `use_custom_op_call`, `parallel_state.py:659-663`) ->
`CudaCommunicator.all_reduce` -> symm-mem / custom AR / pynccl in that order (`cuda_communicator.py:273-339`), i.e. on NCCL
communicators that are **different objects** from the TP torch PG the exchange uses. Interleaving three communicator families
on one stream is legal; the cost is that nothing shares buffers or warm-up with the stock path.

### 3.5 How a device communicator is chosen (stock, for contrast)

`GroupCoordinator.__init__` -> `current_platform.get_device_communicator_cls()` (`parallel_state.py:481-492`;
`vllm/platforms/cuda.py:554-556` -> `CudaCommunicator`), only when `use_device_communicator and world_size > 1`.
`CudaCommunicator`: pynccl always for `world_size > 1` (`cuda_communicator.py:84-91`); custom AR only for `"tp"` groups with
`_ENABLE_CUSTOM_ALL_REDUCE` (set from `--disable-custom-all-reduce` at `gpu_worker.py:1342`, `parallel_state.py:1467-1472`),
world size in `[2, 4, 6, 8]` (`custom_all_reduce.py:52, 105-112`; TP 3 silently loses it), and per call only for world size 2 or
fully NVLink-connected GPUs with inputs under `max_size` (`:230-243`). On an all-PCIe TP-4 box the stock all-reduces therefore
run on pynccl; at TP 2 on custom AR.

---

## 4. CUDA-graph implications

### 4.1 Capture machinery on this base

- `CUDAGraphMode` (`vllm/config/compilation.py:53-63`): `FULL_AND_PIECEWISE = (FULL for uniform decode, PIECEWISE for mixed)`,
  `FULL_DECODE_ONLY = (FULL, NONE)`. With `CompilationMode.VLLM_COMPILE` and `splitting_ops is None`, `splitting_ops` becomes
  `_attention_ops`, which includes `"vllm::mamba_mixer"` (`:747-754, 1113-1122`).
- The runner wraps the whole model in `CUDAGraphWrapper(runtime_mode=FULL)` when the mode has full graphs
  (`gpu_model_runner.py:5398-5402`); piecewise graphs are the compiled graph pieces between splitting ops. At runtime the
  wrapper reads `cudagraph_runtime_mode` and `batch_descriptor` from the forward context (`compilation/cuda_graph.py:240-254`);
  capture is `torch.cuda.graph(cudagraph, pool=..., stream=current_stream())` (`:313-319`), replay `entry.cudagraph.replay()` (`:360`).
- The dispatcher (`vllm/v1/cudagraph_dispatcher.py:166-232`) builds FULL keys for uniform-decode sizes `<= max_num_seqs *
  uniform_decode_query_len` and PIECEWISE keys (relaxed `num_reqs=None, uniform=False`) for all capture sizes; `dispatch`
  (`:234-330`) returns `(mode, padded descriptor)`; `num_tokens_padded = batch_desc.num_tokens` feeds `set_forward_context`
  (`gpu_model_runner.py:3909-3925, 4204-4226, 4368-4374`).
- `capture_model` runs inside `graph_capture(device)` (`gpu_model_runner.py:6748`; `parallel_state.py:1437-1464`), which enters
  only the TP and PP coordinators' contexts (side stream, custom-AR `capture()`), then `_capture_cudagraphs` ->
  `_warmup_and_capture`: `cudagraph_num_of_warmups` eager `_dummy_run(NONE)` passes, then one `_dummy_run(mode,
  is_graph_capturing=True)` (`:6797-6829`). `_dummy_run` asserts the dispatcher agrees with the requested mode (`:5882-5888`).

### 4.2 Where the SG collectives land

- **PIECEWISE (mixed prefill/decode batches, and all prefills)**: `torch.ops.vllm.mamba_mixer` is a splitting op, so the custom op
  (`mamba_mixer.py:259-264, 571-594`; the gate mixer dispatches through the same op, `mamba_mixer_gate.py:49-52`) runs **eagerly**
  between captured pieces. The exchange and both reductions are issued by Python every step; nothing of the mixer is captured.
- **FULL (uniform decode batches)**: the entire forward, mixer op included, is recorded into one graph per batch descriptor; the
  three collectives are **captured** as NCCL kernel launches and replayed with the graph.
- **`enforce_eager`** (both committed e2e tests): `cudagraph_mode = NONE`, nothing captured.
- Evidence they capture and replay correctly: Hazem's `mamba-sg-validation.json` (bf16 1+1 under CUDA graphs vs TP-2 eager,
  17/18 tokens, RMSE 0.097), `jamba-sg-validation.json` (bf16 2+2 with `cudagraph_capture_sizes [1, 2, 4]`, "compile 9.5 s,
  capture 2 s"), and the rotation fixtures under graphs (agent D report lines 16, 18, 45, 210). The 2+2 Jamba run exercises the
  branch-group all-reduce inside graphs (TP 4 > 2).

### 4.3 What can be said about PyTorch 2.11's ProcessGroupNCCL during capture (torch pinned at `requirements/cuda.txt:7`)

From this tree: vLLM treats raw `torch.distributed` NCCL collectives as capturable. `pynccl.py:148-156` explains that
`ncclCommAbort` "can block until all CUDA graphs that captured NCCL ops on this comm are destroyed"; ROCm's TP hot path uses the
base-class `dist.all_gather_into_tensor` inside forward passes that run under FULL graphs (`cuda_communicator.py:357-362`,
`base_device_communicator.py:194-217`); DCP issues `dist.all_to_all_single(..., async_op=True); work.wait()` inside the attention
op (`v1/attention/ops/dcp_alltoall.py:451-457`); custom AR switches to its registered-buffer path when
`torch.cuda.is_current_stream_capturing()` (`custom_all_reduce.py:269-275`). (knowledge) PyTorch's ProcessGroupNCCL is
graph-aware: when the current stream is capturing it still launches the NCCL kernel on its internal per-device stream joined to
the capturing stream through events (so the launch is recorded into the graph as a fork/join), skips enqueueing the work for the
watchdog (no `cudaEventQuery` from another thread during capture) and requires the communicator to exist already; lazy
`ncclCommInitRank` during capture would fail under the default `capture_error_mode="global"` of `torch.cuda.graph`. vLLM
satisfies the last condition structurally: the profile run and the eager warm-ups before each capture (`gpu_model_runner.py:6806-6818`)
drive every communicator the model uses.

### 4.4 The UNIFORM_BATCH pin (`gpu_model_runner.py:7034-7040`): what it does and what it implies

What it does: before scanning the attention groups, it seeds `min_cg_support = AttentionCGSupport.UNIFORM_BATCH` with backend name
`Mamba1AttentionBackend` whenever SG is on. The Mamba builders advertise exactly that (`mamba_attn.py:82`;
`v1/attention/backend.py:590-604` defines `ALWAYS=3 > UNIFORM_BATCH=2 > UNIFORM_SINGLE_TOKEN_DECODE=1 > NEVER=0`). A rank that owns a
Mamba group would reach the same value through the scan (`:7042-7053`); a **gate rank of a pure Mamba model owns no group**
(agent A 7.1), so without the pin its minimum would stay `ALWAYS`. `resolve_cudagraph_mode_and_sizes` then turns a requested
`FULL` into `FULL_AND_PIECEWISE` (attention in splitting ops) or `FULL_DECODE_ONLY` with the warning
`"CUDAGraphMode.FULL is not supported with Mamba1AttentionBackend backend (support: AttentionCGSupport.UNIFORM_BATCH); setting
cudagraph_mode=FULL_AND_PIECEWISE"` (`compilation.py:1338-1362`); the v1 default `FULL_AND_PIECEWISE` passes unchanged.

What it implies:
1. **Lockstep of capture and dispatch.** `initialize_cudagraph_keys` receives the same mode on every rank, so
   `get_capture_descs()` and `dispatch()` agree; without the pin a pure-Mamba gate rank would hold mixed-batch FULL keys that SSM
   ranks lack, capture graphs for descriptors nobody else captures (deadlock in `capture_model` on the all-to-all, inference), and
   at runtime could dispatch FULL where SSM ranks dispatch PIECEWISE.
2. **Identical padding.** `T_pad` seen by `project` is `num_tokens_padded` from the identical `batch_desc` on all ranks
   (`gpu_model_runner.py:3909-3925`), which is what makes the `all_to_all_single` byte counts match (gate sends
   `channels * T_pad`, SSM expects the same). The reorder-threshold append (`:7099-7103`) is the row-order half of the same
   invariant (agent A 7.4).
3. **Scope of capture.** Mixed and prefill batches are never fully captured on any rank under SG, as for stock Mamba-1; the
   exchange is captured only in uniform-decode graphs, whose sizes are bounded by `max_num_seqs` (`mamba_attn.py:177-181`;
   `cudagraph_dispatcher.py:210-222`).
4. **Redundancy if the gate mixer ever becomes a `MambaBase`** (our 558de61 route): the Mamba backend would then be present on
   every rank and the pin and the threshold append would be dead code.

### 4.5 Safety conditions and residual risks inside a captured mixer

Satisfied by the code as written: static `split_sizes` and `peer_order_shift` (computed once, `mamba_sg.py:65-75`); no CPU
data-dependence in `project` except `num_tokens < output.shape[0]` and the static `uneven` flag; at FULL-decode capture the SSM
side's `num_actual_tokens = num_prefill_tokens + num_decode_tokens` (`mamba_mixer.py:341`) equals `T_pad` because
`build_for_cudagraph_capture` builds decode-only metadata for the padded `num_reqs` (`mamba_attn.py:166-183, 378`), so the
`F.pad` branch is not recorded and replay with fewer real requests relies on the runner's padded dummy rows exactly as stock
Mamba does; the gate side always passes `gate.shape[0] == T_pad` (`mamba_mixer_gate.py:56-58`); allocations inside capture
(`empty_like`, `roll`, `.contiguous()`, `torch.mm`, `output = torch.empty_like(hidden_states)` in `models/mamba.py:114`) come
from the graph pool, as for every other captured activation; communicators are initialized before capture (4.3).

Residual risks (inference): (a) the exchange runs on the TP torch PG whose communicator is otherwise idle, so the first
decode step's lazy init happens in the profile run, not in warm-up; fine today, but any future code path that skips the profile
run (e.g. `--kv-cache-memory-bytes` paths that skip profiling) must still issue one eager forward before capture; (b) with
`async_op=False` the collectives are enqueued on the capturing stream synchronously; a future move to `async_op=True` +
`wait()` is also capturable (DCP precedent) but a `work.wait()` omitted inside capture would silently break ordering; (c) all
TP ranks are synchronized at every mixer by the all-to-all even when each has one peer (agent A risk 8); inside a graph this
costs a full-group NCCL kernel per layer rather than a pairwise send/recv.

---

## 5. What uneven roles and other rotation schedules would require at this layer

### 5.1 Uneven shards, e.g. 3+1 on d_inner = 5120 (5120 % 3 = 2)

| component | today | needed |
|---|---|---|
| config | `intermediate_size % gate_size or % ssm_size -> ValueError` (`model.py:1245-1249`) | either relax to "pad to lcm" semantics or accept non-dividing sizes with explicit per-rank partitions |
| shard map | `width = I // role_size`, `start = tp_rank * width`, `peer_width = I // peer_size` (`mamba_sg.py:58-63`) | per-rank boundary arrays (e.g. `[1707, 1707, 1706]`) for both roles; `lo/hi` overlap loop (`:67-74`) generalizes unchanged if it reads boundaries |
| exchange split sizes | one `split_sizes[tp]` per rank, zero for non-peers (`:65-72`) | unchanged in form; values become the overlaps of unequal intervals (a gate rank with full I talks to all three SSM ranks with 1707/1707/1706) |
| wrap handling | `peer_order_shift = wrapped % width` and `roll` (`:75, 107-111, 121-122`) | roll by the exact wrapped channel count (drop `% width`, which only served to make a full wrap the identity) |
| linear layers | `ColumnParallelLinear`/`RowParallelLinear` use `divide(size, tp_size)` (asserts) and loaders use `tp_rank * shard_size` (agent A 4) | per-rank `output_size_per_partition` and loader offsets from prefix sums; `tp_size/tp_rank` overrides are not enough |
| conv/`dt_proj`/`A`/`D` loaders, `get_state_shape` | `tp_rank * width`, `divide(I, tp_world_size)` | per-rank widths; the SSM rank with 1706 channels has a different `MambaSpec` than its siblings |
| scheduler page size | one `MambaSpec` from `get_mamba_state_shape_from_config(tp_world_size=ssm_size)` (`mamba.py:269-282`; `platforms/interface.py:858-862`) | plan with the **largest** shard; `kv_cache_utils` must tolerate per-worker page sizes or every worker must allocate the max (agent 3's slice) |
| `project` numerics | `uneven = gate_size != ssm_size` already selects fp32 `out_proj` accumulation (`mamba_sg.py:56, 127-134`) | unchanged |

Cheaper alternative (inference): zero-pad I to `I_pad = lcm(S, M) * ceil(I / lcm)` (5120 -> 5121 for 3+1) **for both roles**, so
channel axes stay aligned: pad `in_proj` rows of both halves, conv channels, `x_proj` input columns, `dt_proj` rows, `A`/`D`,
and `out_proj` input columns with zeros. Padded channels stay exactly zero (x = 0 through conv with zero bias, scan of zero input
from zero state gives y = 0, `silu(0) = 0`, zero `out_proj` columns), cost ~0.02 % extra work. Touches: the `intermediate_size`
handed to `for_mixer` and the linear layers (`mamba.py:150`, `jamba.py:357`), the loaders (`MambaSGInputProjection._branch_weight`
and the stock column/row loaders need a pad step), `get_state_shape`, and the page-size calculation; the `mamba_sg.py` map
works unchanged on `I_pad`.

### 5.2 Other rotation schedules

- **Any per-mixer value in `[0, TP)`** (rotate every k layers, `rotation = (m // k) % TP`; rotate by `M` so roles flip cleanly;
  reverse direction): touches only `for_mixer` (`mamba_sg.py:35`) and, if fewer than TP values are used, the `rotations` count
  (`parallel_state.py:1832`) or a partition-keyed registry (2.4). Weight loading, cache ownership and the scheduler union already
  follow the per-layer `tp_rank`/role (agent A 8).
- **Rotate only within the SSM role** (fixed gate window, permute which SSM rank holds which channel shard per layer): no new
  communicators (membership fixed); needs a per-layer permutation of the logical SSM rank in `__init__` (`:48-52`) and the peer
  loop, and the per-layer `tp_rank` already propagates to loaders; state ownership stays on the same ranks, so it balances
  nothing and only changes which channels a rank holds. Only useful combined with uneven shards.
- **Rotate per phase** (different roles for prefill and decode): the role fixes which modules exist and which cache spec a layer
  advertises; switching per phase requires both roles' weights and the SSM state on every rank, i.e. replication: a different
  design, not a schedule.
- **Arbitrary gate sets per layer** (e.g. topology-aware: make exchange partners share a PCIe switch): generalize `rotation` to a
  per-layer permutation `perm[m]`; `is_gate = perm.index(r) < M`; `first_peer` arithmetic replaced by lookups; since the
  all-to-all orders chunks by physical rank, the channel blocks must be *permuted*, not rolled (`roll` at `:107-111, 121-122`
  becomes an `index_select` on precomputed indices, or `split_sizes` are reordered with a matching gather). Communicators keyed
  by partition. For M = S the exchange partner is fixed at `(r + TP/2) % TP` today (2.2), so topology choice is currently a
  matter of how the launcher maps TP ranks to GPUs, not of the code.
- **Jamba vs Mamba keying**: Mamba rotates by decoder-layer index (`mamba.py:141`), Jamba by Mamba-mixer index
  (`jamba.py:342-349`); a schedule keyed on the global layer index would need Jamba to pass `layer_idx` instead of `mixer_idx`.

---

## 6. Decision points

`DP-<n> | what is decided | where (file:line) | rule or constraint enforcing it | alternatives the code could support | cost terms (weight bytes per rank, collective bytes and group size, state) | what changing it would touch`

DP-1 | Role sizes come from two explicit flags that must sum to TP, each >= 1 | `vllm/config/parallel.py:128-131, 455-465` | `ssm + gate == tensor_parallel_size`, pydantic `ge=1`, both required when SG on | derive one from TP; default M = TP/2; allow S = 0 or M = 0 (gate-only / stock) | none directly; fixes shard widths I/S and I/M | `arg_utils.py` flags, `parallel.py` validator, tests that pass both sizes
DP-2 | Shards must divide I exactly for both roles | `vllm/config/model.py:1237-1249` | `I % gate_size == 0 and I % ssm_size == 0` | zero-pad I to lcm(S, M); per-rank uneven partitions | per rank `in_proj` half `I/role x H`, `out_proj` `H x I/role`; state `I/S x (N + K - 1)` per layer | `mamba_sg.py:58-75`, linear `divide` asserts and loaders, `get_state_shape`, page size (5.1)
DP-3 | Only native `MambaForCausalLM` / `FalconMambaForCausalLM` / `JambaForCausalLM`, not the transformers backend | `vllm/config/model.py:1222-1236` | architecture allow-list | register other Mamba-1 hybrids (e.g. Zamba, Bamba are Mamba-2 and out of scope) | n/a | `model.py` list, model files calling `for_mixer`
DP-4 | SG excludes LoRA, speculative decoding and the V2 runner | `vllm/config/vllm.py:934-942` | `ValueError` fence | per-feature support (spec decode needs `uniform_decode_query_len > 1` lockstep, which `UNIFORM_BATCH` would allow) | n/a | `vllm.py`, mixer LoRA path (`mamba_mixer.py:498-501`), drafter dispatch
DP-5 | Gate ranks are first in logical order: `offset < M` is gate | `vllm/model_executor/layers/mamba/mamba_sg.py:44`; `vllm/distributed/parallel_state.py:2106-2110, 2116-2120` | positional rule | SSM first (our Nov 1 design); interleaved roles | none | `mamba_sg.py:44, 64`, `parallel_state.py:2103-2121`, `parallel_state.py:1841` slicing, CPU test expectations
DP-6 | Rotation step is one rank per Mamba mixer, `rotation = mixer_index % TP` | `mamba_sg.py:35, 43`; `models/mamba.py:141, 149-151`; `models/jamba.py:342-360` | `sg_rotate_roles` flag; Mamba keys by decoder-layer index, Jamba by Mamba-mixer index | rotate every k layers, by M, by partition; fixed roles | per rank SSM layers `L * S / TP` (state `I/S x (N+K-1) x layers`), gate layers `L * M / TP` | `for_mixer`, `rotations` count (`parallel_state.py:1832`), scheduler layer-name union (agent A 7.2)
DP-7 | One branch coordinator per rotation value, members sorted, gate and SSM lists for every TP group | `parallel_state.py:1829-1850` | built only when `TP > 2`; `assert not _MAMBA_BRANCH_GROUPS` | key by partition (halves count for M = S); build lazily; reuse TP group with masked ranks (impossible with NCCL) | `rotations x 2 x #TP groups` NCCL + gloo PGs per process; each a 2..TP-1-rank NCCL comm with its own buffers | `get_mamba_branch_group`, `destroy_model_parallel`, CPU test monkeypatch of `_MAMBA_BRANCH_GROUPS`
DP-8 | Branch groups have no device communicator and are addressed via `.device_group` with raw `torch.distributed` | `parallel_state.py:1848-1849`; `mamba_sg.py:53-55, 77-79` | `GroupCoordinator` collectives raise without a communicator (`:665-667`) | `use_device_communicator=True` with a name containing `"tp"` to get custom AR for 2-rank groups; pynccl | reductions `[T, R+2N]` and `[T, H]` x dtype in a group of S (or M) ranks, via torch NCCL | `graph_capture()` must enter their `ca_comm.capture()`; one pynccl comm + CA buffers per group; `reduce()` becomes out-of-place
DP-9 | The exchange is one `all_to_all_single` over the whole TP `device_group`, chunks in physical-rank order | `mamba_sg.py:45, 65-75, 105-119` | `all_to_all_single` contract (equal per-peer counts both ways, physical order) -> `split_sizes` by physical rank, `roll` for wrapped peers | pairwise `send/recv` groups (P2P) when M = S; `all_gatherv` (our Nov 1 design); a dedicated exchange communicator | `I/role x T_pad x dtype` sent and received per rank per mixer; group size TP (all ranks synchronized) | `project`, peer bookkeeping, any topology-aware permutation (5.2)
DP-10 | The exchange uses the TP torch ProcessGroupNCCL, not the pynccl/custom-AR communicator the stock TP collectives use | `mamba_sg.py:45` (`tp_group.device_group`) | only `GroupCoordinator.device_group` exposes a torch PG with an all-to-all | pynccl grouped send/recv (`pynccl.py:402-432`); a sibling PG via `make_sibling_device_group` (`parallel_state.py:514-534`) for stream concurrency | an extra NCCL communicator family active per forward | `mamba_sg.py:45`; nothing else
DP-11 | `x_proj` stays input-sharded across SSM ranks and is reduced inside the SSM group (x-side not replicated) | `mamba_mixer.py:129-137, 236-237`; `mamba_sg.py:77-79` | `RowParallelLinear(reduce_results=False)` + branch all-reduce | replicate conv/`x_proj` on SSM ranks (Nov 1 design, no reduce) | `x_proj` weight `(R+2N) x I/S` per rank; 1-2 reductions of `[T_sub, R+2N] x dtype` in S ranks per mixer | mixer `_ssm_transform`, loaders, the Nov 1 arithmetic
DP-12 | `out_proj` is sharded per role and reduced inside each role group; both roles compute it, so the output is replicated by construction | `mamba_sg.py:81-94, 136-137` | `RowParallelLinear(reduce_results=False, input_is_parallel=True)` per role | SSM-only `out_proj` + broadcast (July); fully replicated `out_proj` (Nov 1) | `H x I/role` weight per rank (gate ranks now carry one); reduction `[T_pad, H] x dtype` in role group | `make_out_proj`, gate mixer, loaders (`in_proj.`/`out_proj.` filter), agent A risk 2 (cross-role drift)
DP-13 | Uneven *role sizes* (M != S) accumulate `out_proj` in fp32 | `mamba_sg.py:56, 125-134` | `uneven` flag, CUDA `torch.mm(out_dtype=float32)` | always fp32; bf16 with a full-TP resync all-reduce | doubles the `out_proj` reduction bytes for uneven splits | `project`; quantized `out_proj` incompatibility (agent A risk 1)
DP-14 | Branch groups exist only for role size > 1 and only when TP > 2 | `mamba_sg.py:53-55`; `parallel_state.py:1829` | `tp_size > 1` / `TP > 2` guards | always build (simplifies tests); never build singleton PGs | avoids 1-rank comms at TP 2; singleton PGs still created at TP 3, 1+5 | `mamba_sg.py:53-55`, `parallel_state.py:1829-1842`
DP-15 | The Mamba page size the scheduler plans with uses `tensor_parallel_ssm_size` as the TP world size | `models/mamba.py:269-282`; `models/jamba.py:598-612`; `platforms/interface.py:858-862` | `tp_world_size = ssm_size or tp` | per-worker page sizes; max over roles for uneven shards | state per layer `I/S x (N + K - 1) x dtype` | `get_mamba_state_shape_from_config`, `kv_cache_utils` page-size assumptions (agent 3)
DP-16 | All ranks are forced to the Mamba-1 CUDA-graph floor (`UNIFORM_BATCH`) and reorder threshold 1, independent of owning a Mamba group | `gpu_model_runner.py:7037-7040, 7099-7103` | explicit override when `enable_sg_parallel` | gate mixer advertises the SSM spec (our 558de61) so the floor arises naturally | none; decides which batches are captured (decode only) and the padding both roles see | `_check_and_update_cudagraph_mode`, `calculate_reorder_batch_threshold`, `kv_cache_utils` empty-group handling
DP-17 | Role sizes/ranks are resolved from the *current vLLM config* at construction, not from the branch group objects | `parallel_state.py:2081-2121`; `mamba_sg.py:39-52` | `get_current_vllm_config()` must be set (RuntimeError otherwise) | store sizes on the branch coordinator; pass `ParallelConfig` into `__init__` | none | the CPU test's monkeypatch of `get_current_vllm_config`, `for_mixer` signature

---

## Open questions

1. Was any configuration other than 1+1 and 2+2 ever run with CUDA graphs? Role size >= 3 inside FULL decode graphs (3-rank
   branch all-reduces captured) has no evidence anywhere.
2. Is the "mamba_branch" name without `"tp"` deliberate (to avoid custom AR) or incidental? Lineage B used `mamba_branch_tp`.
   A 2-rank custom-AR path for the `x_proj`/`out_proj` reductions is the cheapest visible speed-up at this layer and only needs
   a device communicator plus a `graph_capture()` hook.
3. Why build TP communicator sets under rotation when M = S yields only TP/2 distinct partitions? Oversight or a plan for
   uneven splits (where all TP are distinct)?
4. Odd TP (3, 6) is admitted for pure Mamba; was it ever run end to end on this branch (Mamba-2.8B passes the vocab check,
   Falcon-Mamba does not)? Should the config layer check `pad_vocab_size(vocab) % TP` and warn about custom AR being disabled?
5. The exchange synchronizes all TP ranks per layer even when each rank has one peer. Was a pairwise `send/recv` on a dedicated
   pair communicator measured against the all-to-all (agent A open question 3 asks the same from the kernel side)?
6. Lazy NCCL initialization of the TP torch PG and the branch PGs relies on the profile run; is there any startup path on this
   base (e.g. `kv_cache_memory_bytes` set, `skip profile`) that reaches capture without an eager forward?
7. For uneven shards, is the padded-I route acceptable to the author (it keeps `mamba_sg.py` unchanged), or is a true uneven
   partition wanted for a reason not visible in the code?
8. Should `sg_rotate_roles` with TP == 2 be rejected or documented? It is accepted, builds no groups, and simply alternates roles.
