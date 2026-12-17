# SSM/gate split: what we keep from Hazem's design, what we change, what is ours

Discussion draft, 2026-12-15 (all six second-pass slices integrated). Built on `docs/hazem_code_map.md` (decision points C1-C15) and the second-pass reports.
This is a design-ownership map, not an experiment plan. Provenance: the Dec design is Hazem's work (commits authored
under Anurag's git identity, Codex-assisted); our prior pieces are the July overlay fix (558de61), the Nov 1
one-collective analysis (negative result) and the measured primitives behind the layout model.

Legend: **keep** = adopt as is; **change** = engineering fix or option inside his design; **contribute** = a research
question his code leaves open and we can own.

## 1. Mechanism (Mamba-1)

| decision point | what his code does | verdict | why |
|---|---|---|---|
| C2 role geometry and rotation | roles are a window on the rank circle, shifted by one rank per mixer | **keep** mechanism; **contribute** the schedule | the mechanism is cheap and general; which schedule to use (per layer, per k layers, partition-keyed, SSM-only) is an open placement question with a capacity effect (20 -> 42 resident sequences on Mamba-2.8B fp32 in his probe) |
| C3 `in_proj` half split through stock loaders | x-half to SSM ranks N-way, z-half to gate ranks M-way | **keep** | clean, reuses the parallel linears; the only constraint is divisibility (C1) |
| C4 x-side sharded inside the SSM group, small `x_proj` reduction | conv, `x_proj`, `dt_proj`, `A`, `D` only on SSM ranks, nothing replicated | **keep** | our Nov 1 alternative (replicate the x-side to drop the reduction) measured 1.5-2.6x slower; his reduction is 384 B per token in a 2-rank group |
| C5 state only on SSM ranks, page size planned with N | gate ranks allocate nothing | **keep** | correct and it is what rotation balances |
| C6 gating after the exchange on both roles | SiLU on gate ranks, `z=None` in the scan, product on both roles | **keep** as long as C9 stands | forced by C9; if `out_proj` moves to one role the fused in-kernel gating returns |
| C7 exchange of partner slices (one all-to-all) | each rank receives only the slice its own channels need | **keep** the principle; **change** the primitive | this is the concatenation idea done right (no replication of vectors); the primitive (torch PG all-to-all with transposes) is the cheapest thing to improve: token-major layout, early `isend` of `silu(z)`, pynccl grouped send/recv |
| C8 padding to `T_pad` on both sides | SSM pads `y`, gate ships all rows | **change** | exchange only the actual tokens in piecewise batches; free in FULL graphs |
| C9 `out_proj` sharded within a role, replicated across roles | both roles compute the output, no broadcast | **keep for now; contribute** the comparison | this is the design's structural cost (2x `out_proj` reads, 25-28 us per layer on Mamba-2.8B at 2+2) and its structural benefit (no broadcast, 2-rank reductions). Whether to replicate across roles (Dec), across all ranks (Nov 1, loses) or not at all plus a broadcast (July) is exactly the shard-vs-replicate rule we want to state generally |
| C10 fp32 accumulation for uneven role sizes | only triggers at M != N | **change** if uneven roles are enabled | bypasses quantized `out_proj`; re-examine once uneven shards exist |
| C11 branch groups without a device communicator | raw `torch.distributed`, no custom all-reduce | **change, now urgent** | on guppy (2026-12-17) the raw 2-rank torch communicators deadlock over PCIe P2P; `NCCL_P2P_DISABLE=1` is the workaround; a pynccl device communicator (as our Nov 1 microbenchmark used) is the proper fix and also enables the custom all-reduce for 2-rank groups |
| C12 lockstep by pinning `UNIFORM_BATCH` and the reorder threshold on all ranks | gate ranks follow the SSM ranks' graph mode and batch order | **keep** | simpler and more general than our dummy-state fix (558de61); costs nothing relative to stock Mamba |
| C13 feature fences (allow-list, no LoRA / spec decode / V2 runner) | hard errors | **keep** | scope control; nothing we need |
| C15 scan output layout and copies | one to four `.contiguous()` copies | **change** | falls out of the token-major exchange |
| invariant 4: residual replicas never re-synchronised | each role group carries its own copy of `h` | **contribute** (verify, then decide) | in bf16 the two copies can drift over depth; whether a periodic re-sync is needed, and what it costs, is open and nobody has looked |

## 2. Role sizes (C1) and the 3+1 question

His divisibility rule admits only 2+2 at TP 4 and 1+1 at TP 2 for the real models. Our Nov 1 analysis found the
SSM side gains little from a third GPU once the state is already halved, and the gate side's work is batch-independent,
so 3+1 is not obviously attractive on Mamba-1. It becomes a **contribute** item only as part of the placement policy:
if the policy says uneven roles pay off somewhere (hybrids, larger `d_inner`, longer prompts), section 4.1 of the code
map lists the two routes (padded shards: local change; truly uneven shards: invasive loader change). Until then:
**keep** the fence.

## 3. Transport and measurement

| item | status | verdict |
|---|---|---|
| NCCL transport on guppy | 4-rank collectives 1.5-3.6x slower under defaults; pair operations unaffected | **contribute**: the fair-baseline finding; every comparison must state the transport |
| layout model from measured primitives | reproduces his design's cost structure; all-to-all unmeasured | **change** (extend `microbench_layer.py` with the all-to-all, copies, torch-PG collectives) |
| his performance evidence | none for the Dec code | **contribute**: the benchmark he never ran, on his code, under both transports |

## 4. Infrastructure and tests

| item | verdict | note |
|---|---|---|
| committed e2e tests (random fixtures, chunked prefill, ownership RPC) | **keep** | portable, offline; extend later with bf16, graphs, prefix caching on |
| Jamba harness | **change** | missing logits processor, hard-coded paths, fixed roles; rebuild as a reusable script |
| `jamba_moe_compat` shim | **drop** | artefact of his container's foreign `_moe_C` |
| our `smoke_sg.py` | **change** | his flags; the invariant is "same groups per index, same `num_blocks`, each Mamba layer owned by exactly N ranks" |
| our `mmp/sg` branch and July overlay | **retire** to history | superseded on every axis |
| our Nov 1 one-collective design | **keep as the negative result** | bounds the design space |
| `NCCL_P2P_LEVEL=SYS` for servers | **keep** (ours) | fairness |
| build in our image | **keep** our editable-from-checkout workflow; **change** the version label | his base builds as is |

## 5. Scheduler, runner, cache (agent 3)

| item | verdict | why |
|---|---|---|
| spec-less gate workers tolerated by the cache pipeline (empty groups kept, `min_num_blocks` over spec-bearing workers, memory steps skip them) | **keep** | general for any layout where some ranks own no state; replaces our dummy-spec fix |
| threshold append and warm-up guard on all ranks | **keep** | required on both models; the warm-up guard is what stops a lone gate rank from issuing collectives |
| `UNIFORM_BATCH` pin | **keep** | no-op on the default mode, needed only for requested FULL graphs |
| layer-name union in the scheduler config | **keep** | cosmetic today, correct under rotation |
| lockstep invariants replicated but unchecked | **change** | add a debug-mode per-step fingerprint (row order, padded token count) across ranks; a same-size permutation corrupts silently, exactly the July failure class |
| prefix-caching parity gap | **contribute** (diagnose) | the code says the cached path's arithmetic depends on chunk structure in stock vLLM and nothing in it is role-dependent; settle it on stock TP first before it is blamed on the split |
| Jamba allocation: shared page tensors on every rank, Mamba page pads the attention page | **contribute** | the allocator's group and page math decides capacity more than the layout does; it belongs in the placement policy (with the halving finding of section 6) |
| graph capture of the raw collectives | **change / verify** | works in his bf16 2+2 log at batch <= 4; unexercised by the test suite; the tests are eager |
| speculative decoding, microbatching | **keep the fence** | the appended threshold would disagree with the builder's if the fence were lifted |

## 6. Hybrids and the road to Mamba-2 / GDN (agent 4)

| item | verdict | why |
|---|---|---|
| his Jamba wiring (mixer by role, rotation over Mamba-layer index, gate weight filter, state shape with N) | **keep** | thin, mechanical, tested |
| the idle-gate-rank argument for hybrids | **contribute** (rewrite it) | in Jamba the SSM-only segment is 2-3 percent of a layer's per-rank bytes; the real cost is +27 / +36 percent mixer weight on both roles. Our PLAN.md rule R7 (phase heterogeneity) must be stated per layer type, not per model |
| cache capacity under the split | **contribute** (new finding) | the SSM rank's Mamba page is `I/2` instead of `I/4`, the hybrid allocator pads the attention page up to it, so the split halves Jamba's cache capacity at equal budget (51 -> 25 requests) and rotation cannot recover it; his data has no TP-4 Jamba capacity cell, ours must |
| rotation's capacity effect | **contribute** (explain, then decide) | it doubles pure Mamba's capacity (one group, layers per rank halve) and does nothing for Jamba (the attention group fixes the divisor); a placement policy has to know the allocator's group math |
| expert parallelism in his probe | **drop** | changes nothing a capacity probe measures |
| `jamba_moe_compat` | **drop** | binary artefact |
| Mamba-2 role split | **do not build as a collective-count play** | there is no mid-block reduction to remove: one collective per block becomes two per rank, `out_proj` doubles, state concentrates; under R5 a predicted loss. Only the smaller reduction group could argue for it, which is the transport-dependent effect we already found on Mamba-1 |
| GDN role split | **do not build as a collective-count play**; **contribute** the mapping | same verdict; plus MTP is the default deployment and the SG fence rejects speculative decoding, Qwen3-Next's interleaved `qkvz` makes `z` strided, sequence-parallel MoE turns `out_proj` into a reduce-scatter. The decision-point registers for Mamba-2 and GDN (agent 4) are the generalisation artefact: the same questions, head-based sharding units, different answers |
| role sizes on Mamba-2 / GDN | **keep** the constraint analysis | roles are head constraints; TP 4 admits only 2+2 in all three families |

What this means for the thesis claim: the gate/SSM split is a Mamba-1 story (the `x_proj` reduction is the only thing it
can remove, and even that is transport-dependent); for Mamba-2 and GDN the decision points we extracted still apply, but
they point toward placements that shard, not replicate, and toward the allocator (page size, group math) as the lever
rather than the collectives.

## 7. The one-line summary for the discussion

Keep his mechanism (roles as a rotating window, partner-slice exchange, both-role `out_proj`, lockstep by pinning),
change its plumbing (exchange primitive and layout, branch communicators, padding, harness), and own the questions his
code answers by fiat: where to replicate versus shard (`out_proj` across roles is one point of a space), which rotation
schedule, whether uneven roles ever pay, how replicas stay consistent in low precision, and how the same decision
points map onto Mamba-2 and GDN.
