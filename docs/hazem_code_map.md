# Code map: Hazem's SSM/gate split (`hazem/switch-ssm-gate`, 55ce7fb on upstream 3034c8d38)

Second-pass reading, 2026-12-15. Sources: `handover/hazem/analysis/pass2_agent*_*.md` (file:line evidence lives there);
first-pass reports `agent_A..D`; design record `docs/hazem_handover.md`. Status: complete (all six agents integrated, 2026-12-15). Line numbers refer to the branch worktree unless marked (base).

## 0. How to read this

Each place where the code decides what is sharded, replicated, exchanged or owned is a **decision point** (section 3).
The agents' per-slice DP lists are merged there into one register (C1..C15) with back-references (A1-DP-n = agent 1's
DP-n, and so on). Section 2 lists the invariants that tie the decision points together; breaking one without the
others is how the July code corrupted outputs. Section 4 lists the extension hooks the code offers.

## 1. Component map

### 1.1 Flags, config, validation (agent 1)

- Four flags on `ParallelConfig` (`vllm/config/parallel.py:124-131`): `--enable-sg-parallel`, `--sg-rotate-roles`
  (both off by default), `--tensor-parallel-ssm-size N`, `--tensor-parallel-gate-size M` (both required when SG is
  on, `N + M == TP`, each `>= 1`; validator `:449-470`). `ModelConfig` (`vllm/config/model.py:1222-1249`) restricts the
  architecture to native `MambaForCausalLM` / `FalconMambaForCausalLM` / `JambaForCausalLM` and requires
  `intermediate_size % N == 0 and % M == 0` (`:1245`). `VllmConfig` (`vllm/config/vllm.py:934-942`) refuses LoRA,
  speculative decoding and the V2 runner.
- Admissible configurations for `d_inner` 5120 / 8192: 1+1, 2+2, 4+4; at TP 3 1+2 / 2+1 for pure Mamba only; TP 6
  2+4 / 4+2. 1+3, 3+1, 6+2, 2+6 are rejected for both real models.
- Nothing per step reads the flags: all readers run at worker init or layer construction. Role sizes are resolved
  from the *current vLLM config* (`get_current_vllm_config()`), not from the group objects (A1-DP-17).

### 1.2 Roles, rotation, communicators (agent 1)

- Roles are a window on the TP rank circle: rank `r` is a gate rank in mixer `m` iff `(r - rotation) % TP < M`, with
  `rotation = m % TP` when rotating, else 0 (`mamba_sg.py:35, 43-44`). Logical role rank = `(r - rotation) % TP`
  (gate) or that minus `M` (SSM); channel shard `[role_rank * I/role, +I/role)`. Mamba keys rotation by decoder-layer
  index (`models/mamba.py:141`), Jamba by Mamba-mixer index (`models/jamba.py:342-349`).
- For equal role sizes the exchange partner of rank `r` is always `(r + TP/2) % TP`; rotation only moves the
  reduction partition, which takes TP/2 distinct values, so half the rotation communicators are duplicates.
- Over depth, with rotation every rank is an SSM rank in `L * N / TP` layers (32 of 64 for 2+2); Jamba's 28 Mamba
  mixers split 14/14 at TP 2 and 4.
- One `GroupCoordinator` per rotation value, each holding a gate list and an SSM list per TP group, built only when
  `TP > 2`, named `mamba_branch`, `use_device_communicator=False` (`parallel_state.py:1829-1850`). Consequence: the
  branch groups are usable only through `.device_group` with raw `torch.distributed`; no pynccl, no custom all-reduce
  (custom AR is enabled only for group names containing `"tp"`, `cuda_communicator.py:48-52`, although it would accept
  2-rank groups).
- Three NCCL communicator families are live in one forward: pynccl-TP (embedding, LM head, Jamba attention and MoE),
  the TP torch ProcessGroupNCCL (the exchange), and the branch torch PGs (the two role reductions).

### 1.3 Mixer dataflow (agent 2)

Per block, 2+2, decode batch of `B` sequences (`T_pad` = padded token count, identical on all ranks):

| step | SSM rank `s` (physical `2+s`) | gate rank `g` (physical `g`) |
|---|---|---|
| 1 | `x = in_proj_x[s](h)`: `[T_pad, I/2]` (x-half rows `[s*I/2, (s+1)*I/2)` of `in_proj`) | `z = in_proj_z[g](h)`: `[T_pad, I/2]` (z-half rows) |
| 2 | conv update on `[B, I/2]` with its conv state | `silu(z)` in place |
| 3 | `x_proj` partial `[B, R+2N]`, **all-reduce in the SSM branch group** (2 ranks), once per prefill/decode sub-batch | |
| 4 | `dt_proj` -> `[B, I/2]`; scan with `z=None` -> ungated `y` `[B, I/2]` (+ state update) | |
| 5 | pad `y` to `T_pad`, transpose to channel-major `[I/2, T_pad]` | transpose to `[I/2, T_pad]` |
| 6 | **one `all_to_all_single` over the TP torch PG**: sends `y` slice to gate `s`, receives `silu(z)` slice from gate `s` (`split_sizes` = channel overlap, one non-zero entry at even splits) | sends `silu(z)`, receives `y` |
| 7 | `gated = y * silu(z)` `[I/2, T_pad]`, transpose back to `[T_pad, I/2]` | same |
| 8 | `out_proj` shard `[H, I/2]` -> partial `[T_pad, H]`, **all-reduce in the SSM branch group**, add full bias once, overwrite `output` | `out_proj` shard, **all-reduce in the gate branch group**, bias, overwrite `output` |

- Completeness: the `N` SSM shards and the `M` gate shards each tile `[0, I)` exactly, so each role group's reduction
  sums over all channels; both groups obtain the same block output without a broadcast.
- At 1+1 the branch groups do not exist: zero reductions, one exchange of `[I, T_pad]` each way.
- Weight loading: stock loaders with per-layer `tp_size/tp_rank` overrides (`linear.py:284-289, 449-457, 1631-1638`
  propagated to `BasevLLMParameter`) plus a half-selector for the packed `in_proj` (`mamba_sg.py:152-166`). Gate layers
  load only `in_proj.*` (z-half) and `out_proj.*`; `conv1d.*`, `x_proj.*`, `dt_proj.*`, `A_log`, `D` are dropped on gate
  ranks (`models/mamba.py:300-318`). `in_proj` bias is sharded with its half; `out_proj` bias is a full copy on every
  rank, added once after the role reduce; `dt_proj` bias goes to the kernels as fp32 `delta_bias`; `D` is stored in
  the model dtype while `A` and `dt_bias` are fp32.
- Memory per rank per layer (bf16): Mamba-2.8B 2+2 SSM 28.2 MB, gate 26.2 MB vs TP-4 20.7 MB; 1+1 SSM 56.4 MB, gate
  52.4 MB vs TP-2 41.3 MB. Falcon-Mamba-7B 2+2 SSM 71.9 MB, gate 67.1 MB vs TP-4 52.7 MB. The whole excess is the
  replicated `out_proj` plus the SSM rank's wider shards.
- Residual stream: nothing re-synchronises the gate group's and the SSM group's copies of `h`; in pure Mamba the only
  TP-wide collectives are the embedding all-reduce and the final logits gather. The first place the two replicas meet
  is the next layer's exchange (`y` from one, `silu(z)` from the other).

### 1.4 Collective paths and CUDA-graph status (agents 1, 6)

- `x_proj` reduce: `torch.distributed.all_reduce` (SUM, in place) on `branch.device_group` (`mamba_sg.py:77-79`),
  skipped at role size 1. Exchange: `torch.distributed.all_to_all_single` on `get_tp_group().device_group`
  (`mamba_sg.py:45, 113-119`). `out_proj` reduce: the branch all-reduce again (`:137`).
- The whole mixer sits inside the opaque custom op `torch.ops.vllm.mamba_mixer` (`mamba_mixer.py:571-595`), a
  splitting op for piecewise compilation. Default `FULL_AND_PIECEWISE`: uniform decode batches run as FULL graphs and
  the mixer with its three collectives **is captured** (raw torch.distributed NCCL collectives are graph-capturable;
  vLLM relies on that elsewhere; Hazem's Nov 29-30 runs captured 1+1 and 2+2 graphs). Prefill and mixed batches run
  PIECEWISE: the mixer executes eagerly between graph pieces. `enforce_eager=True` in the e2e tests captures nothing.
- The `UNIFORM_BATCH` pin (`gpu_model_runner.py:7037-7040`) forces gate ranks (no Mamba cache group, so their backends
  would resolve to `ALWAYS`) through the same mode downgrade as SSM ranks, so `cudagraph_keys`, dispatch mode and
  `num_tokens_padded` are identical on all ranks; otherwise a gate rank would capture mixed-batch graphs alone and
  issue an exchange with no partner. It costs nothing relative to stock Mamba (SSM ranks already had that floor).

### 1.5 Cost anatomy (agent 6) and the corrected layout model

- Decode block at 2+2: SSM rank 10-11 kernels + 3 collectives (stock TP-4: 8 + 2); gate rank 7 kernels + 2
  collectives. Extras: a pad-or-transpose copy of `[I/2, T]`, the `silu(z) * y` product, a transpose copy of
  `[T, I/2]`; on the gate side the SiLU and the same two copies.
- Bytes per token per rank: all-to-all `(I/role) * 2` each way (Mamba-2.8B 5 KB at 2+2, 10 KB at 1+1; Falcon 8 / 16
  KB); `out_proj` reduce `H * 2` inside a role group of 2 (none at 1+1); `x_proj` reduce `(R+2N) * 2` (384 / 576 B)
  per sub-batch. Stock TP: `H * 2` and `(R+2N) * 2` over all TP ranks.
- The structural cost is the replicated `out_proj`: 13.1 MB extra weight read per rank per layer at 2+2 on
  Mamba-2.8B, about 25-28 us, roughly the whole collective saving at B=1. The gate rank idles 20-40 percent of the
  layer waiting for the SSM chain. The choice "SiLU on the gate rank, `z=None` in the scan, product after the
  exchange" is forced by the gate rank also running an `out_proj` shard.
- Eager regime (prefill, mixed, tests): 3-4 torch.distributed calls plus 10-11 kernels per layer, 64 layers deep;
  likely CPU-bound at small batch (inference). The regime that matters for throughput is graph-replayed decode.

Model of his layout from our measured primitives (`scripts/sg/model_hazem_layout.py`, corrections from the audit
applied; still approximate for the all-to-all itself, which was never measured on the 4-rank communicator):

| NCCL | model | B | TP-4 us | Hazem 2+2 us | ratio | gate idle us | TP-2 us | Hazem 1+1 us | ratio | gate idle us |
|---|---|---|---|---|---|---|---|---|---|---|
| default | mamba-2.8b | 1 | 81 | 94 | 1.16 | 16 | 103 | 134 | 1.30 | 11 |
| default | mamba-2.8b | 8 | 92 | 106 | 1.15 | 19 | 109 | 151 | 1.39 | 15 |
| default | mamba-2.8b | 32 | 148 | 132 | 0.89 | 31 | 132 | 201 | 1.52 | 52 |
| default | mamba-2.8b | 128 | 324 | 289 | 0.89 | 104 | 259 | 386 | 1.49 | 172 |
| default | mamba-2.8b | 256 | 574 | 477 | 0.83 | 186 | 430 | 696 | 1.62 | 350 |
| default | mamba-2.8b | prefill 1024 | 2393 | 1522 | 0.64 | 686 | 1367 | 2057 | 1.50 | 936 |
| default | falcon-mamba-7b | 1 | 130 | 160 | 1.23 | 18 | 204 | 269 | 1.32 | 15 |
| default | falcon-mamba-7b | 8 | 161 | 181 | 1.13 | 23 | 219 | 293 | 1.34 | 18 |
| default | falcon-mamba-7b | 32 | 250 | 240 | 0.96 | 56 | 276 | 385 | 1.39 | 83 |
| default | falcon-mamba-7b | 128 | 503 | 438 | 0.87 | 155 | 447 | 703 | 1.57 | 294 |
| default | falcon-mamba-7b | 256 | 1022 | 814 | 0.80 | 308 | 782 | 1321 | 1.69 | 571 |
| default | falcon-mamba-7b | prefill 1024 | 3971 | 2630 | 0.66 | 969 | 2528 | 3788 | 1.50 | 1405 |
| p2psys | mamba-2.8b | 1 | 70 | 94 | 1.35 | 16 | 103 | 134 | 1.31 | 12 |
| p2psys | mamba-2.8b | 8 | 78 | 106 | 1.36 | 19 | 109 | 152 | 1.39 | 15 |
| p2psys | mamba-2.8b | 32 | 104 | 133 | 1.28 | 32 | 133 | 202 | 1.52 | 52 |
| p2psys | mamba-2.8b | 128 | 233 | 290 | 1.24 | 104 | 259 | 386 | 1.49 | 172 |
| p2psys | mamba-2.8b | 256 | 341 | 476 | 1.40 | 186 | 429 | 699 | 1.63 | 351 |
| p2psys | mamba-2.8b | prefill 1024 | 1187 | 1522 | 1.28 | 690 | 1372 | 2071 | 1.51 | 939 |
| p2psys | falcon-mamba-7b | 1 | 124 | 161 | 1.29 | 18 | 204 | 271 | 1.33 | 15 |
| p2psys | falcon-mamba-7b | 8 | 141 | 181 | 1.28 | 23 | 219 | 294 | 1.34 | 18 |
| p2psys | falcon-mamba-7b | 32 | 179 | 241 | 1.35 | 56 | 278 | 388 | 1.40 | 83 |
| p2psys | falcon-mamba-7b | 128 | 334 | 436 | 1.31 | 155 | 448 | 699 | 1.56 | 293 |
| p2psys | falcon-mamba-7b | 256 | 569 | 821 | 1.44 | 310 | 789 | 1325 | 1.68 | 572 |
| p2psys | falcon-mamba-7b | prefill 1024 | 2013 | 2626 | 1.30 | 965 | 2528 | 3773 | 1.49 | 1397 |

Weight bytes per rank per layer (MB, bf16 weights, A fp32): mamba-2.8b: TP-4 20.7, 2+2 SSM 28.2 / gate 26.2, TP-2 41.3, 1+1 SSM 56.4 / gate 52.4; falcon-mamba-7b: TP-4 52.7, 2+2 SSM 71.9 / gate 67.1, TP-2 105.4, 1+1 SSM 143.8 / gate 134.2

Reading: with NCCL defaults his 2+2 is 13-23 percent slower than TP-4 at batch 1-8 and 11-20 percent faster at
32-256, and about 35 percent faster for a 1024-token prefill chunk, all of it bought by replacing two 4-rank
reductions with 2-rank ones and a pairwise exchange on an all-PCIe box; with `NCCL_P2P_LEVEL=SYS` it is 24-44
percent slower everywhere. His 1+1 is 1.3-1.7x slower than TP-2 under either transport. The gate-idle column is the
design's structural loss; the weight-bytes line is its structural cost.

### 1.6 Scheduler, model runner, state cache (agent 3)

- **Gate ranks are spec-less by construction.** `get_kv_cache_spec` asks `AttentionLayerBase` layers only
  (`gpu_model_runner.py:7673-7689`) and `MambaMixerGate` is a `PluggableLayer`, not a `MambaBase`
  (`mamba_mixer_gate.py:15-16`). Pure-Mamba gate workers return `{}`; Jamba gate workers return attention specs only.
  Every other cache change exists to let the stock pipeline tolerate that.
- **Flow.** Specs gathered (`v1/engine/core.py:249`); memory profiled on every worker (`:274-286`); merge and global
  groups (`kv_cache_utils.py:2089-2106`); the stock per-worker projection keeps empty-layer groups (`:2009-2048`); his
  `memory_groups_per_worker` skips spec-less workers for override, auto-fit and the memory check (`:2115-2155`); his
  early return keeps the empty groups with a `num_blocks = 1` placeholder (`:1361-1368`); his `min_num_blocks` over
  spec-bearing workers is written into every config (`:2170-2187`); the scheduler config is the first spec-bearing
  worker's with a per-group union of layer names (`:1807-1824`); per-worker configs are broadcast (`core.py:323`).
- **What a gate rank allocates:** no state tensors, but per-group block tables and slot mappings
  (`v1/worker/block_table.py:79-88`), no metadata builder, a segment-less `KVBlockZeroer`; it still initialises the
  Mamba SSU backend. **For Jamba the saving is zero at allocation:** hybrid grouping pins `group_size` to the attention
  layer count (4), so every rank allocates the same four shared `page x num_blocks` tensors and the Mamba layers alias
  into them (`kv_cache_utils.py:1138-1258, 1402-1420`). That is agent D's "267.4 MB on all four ranks" and Jamba's
  204 -> 204 blocks under rotation, against Mamba-2.8B's 21 -> 43 (single group, `group_size` = Mamba layers on the worker).
- **Which changes are required for what.** Fixed roles on pure Mamba: all four `kv_cache_utils` edits (the base would
  assert `group_size > 0`, then collapse `num_blocks` to 1, then divide by zero in the concurrency estimate because rank 0
  is a gate rank). Fixed roles on Jamba: none of them. The runner threshold append and the warm-up guard are required on
  both models (FlashAttention reports no reorder threshold, so Jamba gate ranks would otherwise end at `None`). The
  `UNIFORM_BATCH` pin matters only when `cudagraph_mode=FULL` is requested. Rotation-only: the layer-name union, which is
  cosmetic for scheduling (no scheduler-side consumer of `layer_names`).
- **Rotation consistency is structural:** global groups projected in order, per-group block tables built from the same
  `SchedulerOutput` on every rank (`gpu_model_runner.py:1449`), metadata built only for owned layers, no rank touches a
  layer it does not own; the only coupling is the position-wise exchange. `[[2],[],[0],[0,2]]` follows from
  `is_gate = (rank - mixer_idx) % 4 < 2` with Jamba's Mamba mixers at layers 0 and 2.
- **Lockstep rests on two replicated, unchecked invariants:** identical row order (same `SchedulerOutput`, threshold 1
  on all ranks via the append at `:7099-7103`, the empty group defeating the `len(kv_cache_groups) == 0` early return at
  `:1119-1120`) and identical padded token count (identical dispatcher keys via the pin at `:7037-7040`). A size mismatch
  errors or hangs in NCCL; a same-size permutation corrupts silently (the F2 class). There is no runtime cross-check.
  Builder-side classification cannot desync the exchange (it is SSM-only and decides the kernel partition only; token
  order is preserved through `cat([decode, prefill])`, `mamba_mixer.py:483-491`). Latent hazards: speculative decoding
  (refused today; if lifted, the appended threshold 1 disagrees with the builder's `1 + k`), DBO / microbatching, and the
  profiling-phase zero-group config on pure-Mamba gate ranks.
- **CUDA graphs.** The pin makes every rank resolve `FULL -> FULL_AND_PIECEWISE` (or `FULL_DECODE_ONLY`) as the Mamba
  backend would (`config/compilation.py:1337-1362`), a no-op on the V1 default. Uniform decode batches are captured as
  FULL graphs including the whole `mamba_mixer` op with the raw collectives inside; mixed batches run PIECEWISE with the
  op as a splitting point, so there the collectives are eager. The raw `torch.distributed` collectives bypass vLLM's
  graph-safe paths and rely on PyTorch's NCCL capture with pre-created communicators (satisfied by the eager warm-up
  runs). The only evidence that FULL decode replay works is his bf16 run log (`cuda_graph_modes {NONE: 2, FULL: 3}`,
  2+2, batch <= 4); both committed GPU tests are eager.
- **Prefix caching.** "All" mode is the only place where chunk structure enters the arithmetic: scan chunking switches
  from 2048 to `block_size` tokens (`selective_scan_fwd.cu:162-163`), the initial state comes from
  `cache_indices[initial_state_idx]`, a snapshot is taken at every chunk end (`:325-343`); the conv kernel likewise
  (`causal_conv1d.py:93-115, 200-235`); block indices from `cdiv(num_computed, bs) - 1` (`mamba_attn.py:337-366`). None of
  it is role- or layout-dependent, and his `forward_impl` passes the stock arguments unchanged. **Hypothesis for the
  5e-4 to 9e-4 gap (inference):** a stock chunk-structure dependence of the prefix-cached path exposed by non-identical
  chunking between the compared runs, not an SG bug. Evidence: layout-dependent arithmetic is bounded by the 3e-7 seen
  with prefix caching off; two plain TP-3 runs differed by 1.3e-4 under different chunking; fixed vs rotated 1+2 differ
  by 8.9e-4 with caching on but 3e-7 with it off while 2+1 agrees. What would settle it: stock-only TP 1 / 2 / 4 with
  caching on and per-step scheduled-token counts logged, then a `--mamba-block-size` sweep.
- **Warm-up and dummy runs.** The FlashInfer mixed-batch dummy forward is disabled on all ranks under SG
  (`kernel_warmup.py:134-149`) because its predicate is evaluated per rank from local attention groups: a Jamba gate rank
  (all FlashInfer) or a pure-Mamba gate rank (empty groups) would otherwise run a collective-bearing forward alone. Profile
  and dummy runs on SSM ranks take the `attn_metadata is None` branch and exchange the un-scanned conv input
  (`mamba_mixer.py:326-333`), keeping the collective sequence matched while skipping the SSM kernels as stock does.
- **Memory asymmetry** is real only for pure Mamba with fixed roles (gate HBM idle); rotation spreads the state and
  doubles `num_blocks` for single-group models; hybrids are unchanged either way (and, per 1.7, lose half their capacity
  to page padding).

### 1.7 Jamba, Mamba-2, GDN (agent 4)

**Jamba (his change is thin).** Three imports, an `sg_exchange` kwarg on `JambaMambaDecoderLayer`, mixer class chosen
by `sg_exchange.is_gate`, a `mixer_indices` map so the rotation index is the position among Mamba layers, a gate-rank
weight filter in `load_weights`, and the scheduler state shape computed with `tensor_parallel_ssm_size`
(`models/jamba.py:29-31, 131-164, 340-373, 439-455, 606-612`). Attention, MoE and MLP are untouched: both roles run
stock TP over the whole TP group in every non-mixer op.

- Jamba-v0.1 arithmetic (H 4096, 32 layers, 32 q / 8 kv heads, `d_inner` 8192, 16 experts top-2 on the 16 odd layers,
  attention on layers 4, 12, 20, 28): per-layer weight bytes at 2+2 vs TP-4: Mamba mixer 67.1 MB (gate) / 71.8 MB (SSM)
  vs 52.7 MB; attention 21.0 MB, dense MLP 88.1 MB, MoE 88.1 MB per touched expert slice, on every rank regardless of
  role. The SSM-only segment a gate rank waits for is about 4.8 MB of weights plus 156 KB per sequence of state per
  layer: 2-3 percent of a Mamba+MLP layer's per-rank bytes. **In hybrids the idle gate rank is a small effect; the real
  cost is +27 / +36 percent mixer weight on both roles** (+6.7 / +8.8 percent of the per-step read at B=1, +1.6 / +2.1
  percent at saturation), which reproduces his parameter deltas exactly (12.89 G per TP-4 rank; 13.10 G gate; 13.16 G SSM).
- Collectives per Jamba layer: TP-4 does three 4-rank all-reduces on a Mamba layer (`x_proj`, `out_proj`, FFN) and two on
  an attention layer; 2+2 does per Mamba layer SSM 4-5 (one or two 2-rank `x_proj`, one TP-wide all-to-all, one 2-rank
  `out_proj`, one 4-rank FFN) and gate 3.
- **Why rotation left Jamba's capacity unchanged (204 blocks, 25 requests) but doubled Mamba-2.8B's:** blocks =
  `available // page_size // max_layers_per_group_on_this_worker` (`v1/core/kv_cache_utils.py:1404-1412, 1006`); Jamba's
  groups are seven Mamba groups of four layers plus one attention group of four, the attention group sits on every rank
  in every layout, so the divisor is four whether a rank holds 28 or 14 Mamba layers, and each request takes one block per
  group. Pure Mamba has one group whose per-rank layer count halves under rotation.
- **Derived: the split halves Jamba's cache capacity relative to TP-4 at equal budget.** The SSM rank's Mamba page holds
  `I/2` instead of `I/4` channels, the hybrid allocator pads the attention page up to it, so the attention block goes from
  80 to 160 tokens (`platforms/interface.py:892-907` base) and the page from 164 KB to 328 KB: 409 blocks / 51 requests
  for TP-4 vs 204 / 25 for the split. Rotation cannot recover it. The same formulas reproduce his logged page-padding
  percentages and his `block_size 160`.
- Side finding: the Dec 6-10 AIPerf server's `/metrics` label `block_size 160` is consistent only with an SG split with
  SSM role size 2 (stock TP-4 gives 80), so the four-day run **was served by the split** (fixed or rotated; dtype open).
- The `jamba_moe_compat` plugin bridges a binary/source mismatch (6-argument `topk_softmax` in both trees, 7-argument
  `_moe_C.abi3.so` in his container); nothing on the branch depends on it. Expert parallelism changed nothing in his
  capacity probe because EP changes nothing a capacity probe measures: `tp_size=1, ep_size=TP` gives each rank four whole
  experts instead of quarter slices of sixteen, identical bytes, routing replicated, output still one TP all-reduce.

**Mamba-2 (stock `MambaMixer2`, unchanged in both trees).** `in_proj` packs `[z | x | B | C | dt]`; `z` is chunk 0 and is
read in Python after the `mamba_mixer2` custom op, which sees only `xBC` and `dt` (`mamba_mixer2.py:328-340, 553-564,
674-678`). The join is `y * silu(z)` elementwise **before** a grouped RMSNorm with group `I/G` channels (`:80, 112,
134-139`). Under TP > 1 the norm runs in PyTorch and all-reduces a `[T, 1]` fp32 sum of squares over the TP group only
when `n_groups == 1` (`:116-124`); no collective when `n_groups % TP == 0` (Nemotron, G = 8); other cases rejected
(`:289-292`). Stock TP block: one all-reduce `[T, H]` (two when G = 1).

**GDN (`QwenGatedDeltaNetAttention`).** The gate path is `z` alone (one third of `in_proj_qkvz` for Qwen3.5); `q, k, v,
b, a, A_log, dt_bias`, the conv and both states are recurrence path, including the delta-rule decay and beta gates. The
custom op already excludes `z` (`qwen_gdn_linear_attn.py:937-965`); the join is `rmsnorm_head(y) * silu(z)` per value
head with `norm_before_gate=True` (`:537-544`), so no cross-rank reduction ever. Stock TP block: one all-reduce `[T, H]`
(or a reduce-scatter under sequence-parallel MoE).

**Feasibility verdict.** In Mamba-2 and GDN there is no `x_proj`-type mid-block reduction to remove, so a gate/SSM role
split cannot lower the collective count: one collective per block becomes two per rank (TP-wide exchange plus role-group
all-reduce), `out_proj` is replicated across roles, and the recurrent state concentrates on `N` ranks (per-rank state
times `TP/N`). Per step: Nemotron 52 -> 75 collectives, Qwen3.5 80 -> 110. Under PLAN.md rule R5 that is a predicted
loss; only the smaller reduction group argues for it. Role sizes become head constraints: Mamba-2 needs
`num_heads % role == 0` and (`n_groups % role == 0` or `n_groups == 1`) (`mamba_mixer2.py:285-292`), Nemotron roles in
{1, 2, 4, 8}; GDN needs `num_v_heads % role == 0` and `num_k_heads % role == 0` with each key head's value heads
co-located (`fla/ops/fused_recurrent.py:64, 284`), Qwen3.5 roles in {1, 2, 4, 8, 16}. The exchange unit is a head (64 or
128 channels), not a channel; TP 4 admits only 2+2 in all three families.

Weight arithmetic at 2+2 (bf16, per layer per rank): Nemotron Mamba-2 gate 22.0 MB / SSM 27.7 MB vs TP-4 19.4 MB;
Qwen3.5 GDN gate 16.8 MB / SSM 25.3 MB vs TP-4 16.9 MB (the gate rank breaks even only because `z` is a third of `qkvz`
and `out_proj` doubles). Exchange 4,096 B per token each way at N = 2; role all-reduce 5,376 B (Nemotron) / 4,096 B
(Qwen3.5) per token; recurrent state per SSM rank per sequence per layer 1.05 MB fp32 (Nemotron) / 524 KB bf16
(Qwen3.5), twice the TP-4 figure.

Ranked blockers. Mamba-2: the grouped norm built with the TP world size and its G = 1 variance all-reduce
(`mamba_mixer2.py:77-78, 88-89, 116-124`); the five-chunk `in_proj` with the G = 1 group-replication loader
(`:328-340, 341-435`); the Mamba-2 metadata builder, threshold and graph floor on spec-less ranks (his runner names
Mamba-1 only); the scheduler state shape from `tensor_parallel_size` (`nemotron_h.py:861-863`). GDN: speculative decoding
(MTP) is the default deployment and the SG fence rejects it (`config/vllm.py:934-942`); Qwen3-Next's interleaved `qkvz`
makes `z` a strided row set (`qwen_gdn_linear_attn.py:568-592, 646-696`; Qwen3.5's `[q, k, v, z]` layout is clean);
sequence-parallel MoE turns `out_proj` into a TP-wide reduce-scatter (`qwen3_next.py:427-447, 536-546`); state shape
from `tensor_parallel_size` (`qwen3_next.py:859`); FLA's fp32 refusal (`fla/ops/chunk.py:213-215`) rules out an fp32
parity test like his Jamba one. Decision-point registers DP-J1..J10, DP-M1..M10, DP-G1..G12 are in the agent report.

## 2. Invariants the design relies on

1. Every TP rank sees the same `SchedulerOutput`, the same cudagraph mode and the same `T_pad`, and issues the same
   collective sequence in the same order (gate ranks included, also for empty and dummy batches). Breaking it hangs or
   corrupts the exchange.
2. Both roles tile the channel range `[0, I)` exactly and in the same order; shard boundaries are `role_rank * I/role`
   with `I % role == 0`. The exchange is symmetric because the channel overlap is a symmetric function of the two shards.
3. Batch order is identical on all ranks: the Mamba1 reorder threshold is appended on every rank (gate ranks own no
   Mamba cache group); classification of prefill vs decode uses the same CPU inputs on all ranks.
4. The gate group and the SSM group each hold a complete residual stream; they are never re-synchronised in pure
   Mamba. Correctness in low precision therefore rests on the two replicas computing bit-for-bit the same `out_proj`
   sums, which they do not (different communicators, different shard boundaries at uneven sizes): the fp32 path exists
   for the uneven case only.
5. The scan kernels never see the gate (`z=None`); gating happens after the exchange on both roles.
6. Branch groups exist only when `TP > 2` and role size `> 1`; at 1+1 there are no role reductions at all.

## 3. Decision-point register (Mamba-1 core and cache)

| id | decision | where | constraint | alternatives in reach | cost | sources |
|---|---|---|---|---|---|---|
| C1 | role sizes from two flags, `N + M = TP`, `I % N = I % M = 0` | `parallel.py:128-131, 455-465`; `model.py:1237-1249` | pydantic + exact divisibility | derive `M` from `TP`; pad `I`; uneven shards | fixes every shard width below | A1-DP-1/2, A2-DP-16 |
| C2 | roles positional, gate first; rotation = mixer index mod TP | `mamba_sg.py:35, 43-44, 64, 71-72`; `parallel_state.py:2103-2121` | window on the rank circle | SSM first; rotate every k layers; by partition | `TP` branch communicators under rotation | A1-DP-5/6, A6-DP-11 |
| C3 | `in_proj` cut into x-half (SSM, N-way) and z-half (gate, M-way), column-sharded by the stock loader | `mamba_sg.py:143-166`; `linear.py:446-457` | `divide(I, role)` | padded or uneven shards | `(I/role) * H * 2` B per rank | A2-DP-1/2, A6-DP-6 |
| C4 | conv, `x_proj`, `dt_proj`, `A`, `D` on SSM ranks only; `x_proj` input-sharded and reduced in the SSM group per sub-batch | `mamba_mixer.py:96-170, 235-237`; `mamba_sg.py:77-79` | scan needs full `dt, B, C` on every SSM rank | replicate x-side (our Nov 1 idea, loses); compute `x_proj` on one rank and broadcast | reduce `(R+2N) * 2` B/token in N ranks | A2-DP-3..9/12, A1-DP-11, A6-DP-5 |
| C5 | conv and temporal state on SSM ranks only, width `I/N`; gate mixer has no cache spec; page size planned with `N` | `mamba_mixer.py:506-521`; `mamba_utils.py:146-159`; `models/mamba.py:269-282` | `divide(I, N)` | dummy spec on gate ranks (our 558de61) | state `I/N x (K-1 + N_state)` per block per layer | A2-DP-13/14, A1-DP-15 |
| C6 | SiLU on gate ranks, scan with `z=None`, product on both roles after the exchange | `mamba_mixer_gate.py:55`; `mamba_mixer.py:319, 417, 475`; `mamba_sg.py:120` | gate rank needs the gated value for its `out_proj` shard | fused in-kernel gating if only one role did `out_proj` | +1 SiLU, +1 product, 2 copies per role | A2-DP-15, A6-DP-1/7 |
| C7 | one `all_to_all_single` on the TP torch PG, channel-major `[I/role, T_pad]`, split sizes = channel overlaps | `mamba_sg.py:45, 65-75, 105-119` | equal per-peer counts both ways; physical rank order | pairwise `isend/irecv`; pynccl grouped send/recv; `all_gatherv` | `(I/role) * 2` B/token each way | A1-DP-9/10, A6-DP-2 |
| C8 | SSM side pads `y` to `T_pad`; gate side ships all `T_pad` rows | `mamba_sg.py:103-104, 140`; `mamba_mixer_gate.py:57` | equal column counts on both sides of the exchange | exchange only `T_a` rows (gate can read `attn_metadata`) | padding rows through exchange, product, `out_proj`, reduce (piecewise only) | A2-DP-17, A6-DP-8 |
| C9 | `out_proj` sharded within a role, replicated across roles, reduced inside the role group; bias full copy added once; `output` overwritten | `mamba_sg.py:81-94, 136-140` | both roles must produce the full output without a broadcast | SSM-only `out_proj` + broadcast (July); fully replicated (Nov 1) | `H * (I/role) * 2` B weights per rank (the 2x), reduce `H * 2` B/token in a role group | A2-DP-10/11, A1-DP-12, A6-DP-3/13 |
| C10 | uneven role sizes accumulate `out_proj` in fp32 | `mamba_sg.py:56, 125-134` | replica agreement when shard boundaries differ | bf16 + post-hoc check; fp32 on one role | 2x reduce bytes; bypasses quantized `out_proj` | A1-DP-13, A6-DP-10 |
| C11 | branch groups: one per rotation, only `TP > 2`, no device communicator, raw torch.distributed | `parallel_state.py:1829-1850`; `mamba_sg.py:53-55` | `GroupCoordinator` collectives need a communicator | name with `"tp"` + device communicator -> custom AR for 2-rank groups; key by partition | `rotations x 2 x #TP groups` NCCL+gloo PGs per process | A1-DP-7/8/14, A6-DP-4/12 |
| C12 | `UNIFORM_BATCH` cudagraph floor and Mamba1 reorder threshold forced on all ranks | `gpu_model_runner.py:7037-7040, 7099-7103` | lockstep of mode, padding, row order | gate mixer advertises the SSM spec | none vs stock Mamba | A1-DP-16, A6-DP-9 |
| C13 | architecture allow-list; LoRA, spec decode, V2 runner excluded | `model.py:1222-1236`; `vllm.py:934-942` | fences | per-feature support | n/a | A1-DP-3/4 |
| C14 | role sizes resolved from the current vLLM config at construction | `parallel_state.py:2081-2121`; `mamba_sg.py:39-52` | config context must be set | store on the coordinator | n/a | A1-DP-17 |
| C15 | scan output layout: decode row-major, prefill channel-major, mixed `cat` | `mamba_mixer.py:465, 481, 488` | kernel stride requirements | token-major exchange at even splits removes copies | 1 (decode) to 4 (prefill) copies | A6-DP-14 |
| C16 | gate ranks have no cache spec; the pipeline tolerates spec-less workers (empty groups kept with a placeholder, `min_num_blocks` over spec-bearing workers, memory steps skip them) | `kv_cache_utils.py:1361-1368, 2115-2155, 2170-2187`; `gpu_model_runner.py:7673-7689` | stock asserts `group_size > 0` and divides by group count | dummy spec on gate ranks (our 558de61) | pure Mamba: gate HBM idle unless rotating; Jamba: no saving (shared page tensors) | A3-DP |
| C17 | scheduler config = first spec-bearing worker, per-group union of layer names | `kv_cache_utils.py:1807-1824` | scheduler needs one view; ranks own different layers under rotation | any spec-bearing worker | none (cosmetic today) | A3-DP |
| C18 | hybrid page size and group count: `group_size` pinned to the attention layer count; Mamba page = `I/N` channels pads the attention page | `kv_cache_utils.py:1138-1258, 1402-1420`; `platforms/interface.py:892-907` (base) | stock hybrid allocator | per-role page sizes; smaller `N`-independent page via `N = TP` for the page only | Jamba capacity halves vs TP-4 at equal budget | A3, A4 |
| C19 | lockstep invariants (row order, padded token count) replicated, never checked | `gpu_model_runner.py:1119-1120, 7037-7040, 7099-7103` | identical inputs on all ranks | per-step fingerprint cross-check (debug mode) | none | A3 |
| C20 | warm-up: FlashInfer mixed-batch dummy forward disabled on all ranks under SG; profile runs exchange the un-scanned conv input | `kernel_warmup.py:134-149`; `mamba_mixer.py:326-333` | collective sequence must match across roles | role-aware predicate | one fewer warm-up forward | A3 |

The mirrored registers for Jamba (DP-J), Mamba-2 (DP-M) and GDN (DP-G) are in
`handover/hazem/analysis/pass2_agent4_jamba_gdn.md`; agent 3's twelve cache decision points are in
`pass2_agent3_scheduler_runner_cache.md` (condensed here as C16-C20).

## 4. Extension hooks visible in the code

### 4.1 Uneven role sizes (3+1 on `I = 5120`)

As the code stands, 3+1 dies at `model.py:1245-1249`; without that fence it would die in `divide()` at every SSM-side
linear (`linear.py:457, 1638`), in the state shape (`mamba_utils.py:154, 157`) and in the gate rank's split sizes
(sum 5118 vs 5120, `mamba_sg.py:58-72`). Two routes (agent 2, section 4):

- **(a) zero-padded shards** (`I_pad = ceil(I/N) * N`): change the fence to compute the padded size; widths and
  clamped overlaps in `mamba_sg.py:58-75` with zero split sizes for tail channels; `output_size = I_pad` for conv,
  `in_proj`, `dt_proj` (`mamba_mixer.py:96-103, 118-126, 141-149`) with clamped, zero-filled loaders
  (`linear.py:549-551, 496-506`; `parameter.py:149-154`); `input_size = I_pad` for `x_proj` and `out_proj` with zero
  columns (`linear.py:1701-1703`; `parameter.py:221-224`); neutral `A`, `D = 0`, `dt_bias = 0` for padded channels; state
  width `I_pad / N`; the half-selector compares against `2 * I` instead of `2 * output_size`. Leaves the exchange
  logic untouched; wastes `I_pad - I` channels of state and compute.
- **(b) truly uneven shards** (`w_r = I // N + (r < I % N)`): the all-to-all needs no change (per-peer split lists
  already exist; bytes in equal bytes out); prefix-sum boundaries in `mamba_sg.py:58-75`; per-rank partition sizes
  instead of `divide()` in `linear.py:457, 1638` and prefix-sum offsets in the loaders (`linear.py:549-551, 1701-1703`;
  `parameter.py:149-154, 221-224`: the invasive part, `BasevLLMParameter` only knows `tp_rank/tp_size`); `A`/`D` offsets
  (`mamba_mixer.py:152-155`); per-rank state widths (`mamba_utils.py:146-159`) with the page size planned on the
  **maximum** width (`models/mamba.py:276-282`); redefine `uneven` as "shard boundaries differ between roles".

### 4.2 Rotation schedules

Rotation is a single integer per mixer (`mamba_sg.py:35, 43`); the communicator set is keyed by it. Alternatives that
touch only `for_mixer` and the group construction: rotate every k layers, rotate by `M`, key communicators by
partition (halves their number at `M = N`), rotate only the SSM window. Rotation at TP 2 is accepted, builds no groups
and simply alternates roles.

### 4.3 Cheapest speed-ups visible (agent 6, section 5; none implemented)

1. Exchange token-major at even splits and delete both transposes (`mamba_sg.py:107-111, 123`): 2 kernels per role
   per block.
2. Send `silu(z)` early with `isend/irecv` so half the exchange overlaps the SSM chain (`mamba_sg.py:113-119`,
   `mamba_mixer_gate.py:55`, `mamba_mixer.py:384`).
3. `out_proj` straight into `output` with an in-place reduce (`mamba_sg.py:136-140`): one `[T_pad, H]` copy per rank.
4. Give the branch groups a device communicator and a name containing `"tp"` so the two 2-rank reductions use the
   custom all-reduce (`parallel_state.py:1845-1848`; `custom_all_reduce.py:241-242` accepts 2-rank groups).
5. Exchange only `T_a` columns in piecewise batches by reading `attn_metadata` on the gate rank
   (`mamba_mixer_gate.py:54-58`).
6. Persistent `recv` / `gated` / `projected` buffers (eager mode only).
7. Reduce-scatter plus sequence-parallel RMSNorm for the `out_proj` reduce: the only lever on its bytes, not cheap.

### 4.4 Measurement gaps for the model (agent 6, section 4.2)

`all_to_all_single` on the 4-rank TP PG with two zero splits (`[I/2, B]` each way) and the 1+1 `[I, B]` exchange on a
2-rank communicator; `mul` and transpose copies at `I/2`; the piecewise pad; the output copy and bias cast; the
prefill `.contiguous()` copies; branch collectives through the torch PG inside a graph versus pynccl.

## 5. Tests, harness, readiness (agent 5)

### 5.1 What the committed tests cover

- One CPU test of the role/shard math (TP 8 gate 2; TP 3 gate 1; TP 3 gate 2). One 2-GPU test: random 2-layer
  Mamba-1, TP 2, 1+1 fixed and rotated vs stock TP 2. One 4-GPU test: random 4-layer Jamba, TP 4, 2+2 fixed and
  rotated vs stock TP 4, plus a per-rank state-ownership RPC asserting `[[2],[],[0],[0,2]]`. Three KV-cache unit tests
  (six cases). Both GPU tests: fp32, eager, prefix caching off, chunked prefill with 32-token chunks (forces mixed
  batches), `max_num_seqs 2`, four greedy tokens, full-vocab raw logits, threshold identical token ids and per-position
  RMSE `< 1e-4`. His JSON records 79 passed.
- Fully offline and portable: seeded random `save_pretrained` fixtures; the Jamba test writes a tuned MoE config named
  after the actual GPU; RPC through `worker_extension_cls`, so no insecure-serialization env. With fewer GPUs visible
  the GPU tests are **skipped, not failed**; each visible GPU needs about 20 percent free. Commands for 2 and 4 GPUs
  are in the report, section 1.4; 1-3 minutes per GPU test (inference).

### 5.2 The Jamba harness cannot run as copied

`run.py` imports a missing `fixed_continuation:FixedContinuation` logits processor (about 40 lines: force the next
token from `extra_args["continuation"]` indexed by the output length; vLLM's `tests/v1/logits_processors/utils.py`
`DummyLogitsProcessor` is a near drop-in template), hard-codes the model snapshot path and tokenises with the constant
rather than `--model`, encodes fixed roles (rotation fails its assert), and `compare.py` writes to `/mnt/data`.
`compare.py` reports RMSE, relative RMSE, max-abs and top-1 of 18 tokens, cold and warm, with no threshold.

**Do not carry the `jamba_moe_compat` shim over.** The compiled `topk_softmax` schema is the same six-argument form in
his base, his branch and our v0.24.0 fork; the seven-argument `is_padding` form came from the foreign `_moe_C.abi3.so`
in his container.

### 5.3 Coverage map

| property | committed tests | his manual validations | our `smoke_sg.py` (July code) |
|---|---|---|---|
| fp32 parity vs TP | fixtures | real Mamba-2.8B, Jamba-v0.1 | no |
| chunked prefill, scheduler/cache consistency | yes | yes | partly |
| uneven roles (1+2, 2+1) | CPU math only | fp32 on Mamba-2.8B | no |
| bf16 | no | yes, no threshold | yes (July code) |
| CUDA graphs on | no (eager) | manual bf16 1+1, fp32 fixtures | no |
| prefix caching on | no | yes, with the unexplained 5e-4 to 9e-4 fp32 gap | no |
| concurrency above 4 | no | capacity probes only | 8 |
| rotation on real checkpoints | no | capacity only | n/a |
| Falcon-Mamba, long generations (> 8 tokens), bf16 rotation, speculative decoding, LoRA, any performance of the Dec code | no | no | no |

### 5.4 Running his branch in our environment

- Our `mmp:sg-src` image can build his base as-is: torch 2.11.0 and the CUDA toolchain unchanged; the new pins
  (torchcodec, PyNvVideoCodec, nvtx, flashinfer 0.6.13, humming, tokenspeed-mla) are optional and off the Mamba/Jamba
  import path; no new build dependency; a new pure-C++ `fs_io_C` extension with a guarded import; `_C_stable_libtorch`
  sources reshuffled; the vllm-flash-attn tag moved, so the first build needs network; CUTLASS unchanged; `_qutlass_C`
  still not built for sm_86 (harmless). Rebuild 20-30 minutes (inference). Caveat: `SETUPTOOLS_SCM_PRETEND_VERSION=0.24.0`
  in our Dockerfile and build script mislabels the build.
- `smoke_sg.py` needs the flag change (`enable_sg_parallel=True, tensor_parallel_ssm_size, tensor_parallel_gate_size`,
  optional `sg_rotate_roles=True`) and a new rank criterion. Under his design gate ranks keep an **empty cache group at
  the same index** and get the Mamba1 reorder threshold appended, so our "zero groups or None threshold" check is
  vacuous. The code's invariant: same group count and specs per index on every rank, same `num_blocks`, same non-None
  reorder threshold, each Mamba layer owned by exactly `N` ranks (fixed: all SSM ranks; rotated: rank `r` owns layer
  `L` iff `(r - L) % TP >= M`), `kv_cache_tensors` empty on ranks owning nothing.
- Server flags: `--enable-sg-parallel --tensor-parallel-ssm-size N --tensor-parallel-gate-size M [--sg-rotate-roles]`.
  His runs: multiprocessing executor, bf16, TP 4 2+2, `max_model_len 4096`, chunked prefill 512, `max_num_seqs 4`,
  `async_scheduling=False` (Jamba only), prefix caching on in the harness and off in the tests and the Dec 6 server.
- Protocol consequences: the 3+1 and 1+3 cells are impossible on both real models; feasible cells are TP-4 stock vs 2+2
  fixed vs 2+2 rotated (and TP-2 vs 1+1). "CUDA graphs on" under SG means FULL graphs for uniform decode batches only,
  as for stock Mamba-1. `NCCL_P2P_LEVEL=SYS` is orthogonal to his raw torch.distributed collectives (it changes the
  transport underneath both designs). `--max-num-seqs 128` is far beyond anything validated (four resident sequences).
- AIPerf: his scripts need aiperf 0.14 (`--public-dataset speed_bench_throughput_1k`, comma-list concurrency sweeps,
  `--ui simple`, `min_tokens:1`); our 0.11.0 flags still exist in the current CLI. Worth adopting: `--ui simple`,
  model discovery via `/v1/models`, timestamped artifact directories. AIPerf records nothing about the server, so the
  launcher must.

### 5.5 Portable pieces from the Nov 22 tests

Config/CLI tests port with four renames and one semantic change (zero role size now rejected at field level, which
removes the degenerate gate-only layout that produced garbage); the lifecycle test ports in spirit; the role-math test
is superseded by the Dec CPU test; the signed-product emulation tests a removed function, but its
monkeypatch-the-collective technique is the only CPU route to a value-level check of `MambaSGExchange.project()`,
which the Dec branch lacks. The Dec branch has no unit test for the architecture/divisibility rule, the LoRA and
speculative-decoding exclusions, or CLI parsing.

### 5.6 Readiness blockers, ranked (agent 5, section 7)

1. The prefix-caching parity gap against the `1e-4` threshold, with the benchmark's effective default unverified.
2. 3+1 and 1+3 cells infeasible without the shard work of section 4.1.
3. The Jamba harness is not reproducible as copied (missing module, hard-coded paths, fixed roles).
4. Four free GPUs needed; the GPU tests skip silently with fewer.
5. First build needs network; the version label is wrong.
6. `smoke_sg.py` rewrite (flags and invariant).
7. Graph mode pinned to uniform batches and kernel warm-up skipped under SG.
8. Coverage gaps of section 5.3.
9. AIPerf version split (0.11 vs 0.14).
10. RPC plumbing (insecure-serialization env or an importable worker extension).

Resolved non-blockers: the MoE shim is unnecessary; `tests/utils.py`'s `import anthropic` is satisfied by the
requirements.
