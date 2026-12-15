# Pass 2, agent 2: the mixer dataflow of `hazem/switch-ssm-gate` (tensor-level account)

Date: 2026-12-15. Read-only reading of `/tmp/pace-vllm-hazem` (detached at 55ce7fb = `hazem/switch-ssm-gate`) against `/tmp/pace-vllm-base` (upstream 3034c8d38). Nothing was executed.
Citations `path:line` are lines of the file in the **hazem worktree** unless marked "(base)". "(inference)" marks my reading of behaviour I could not run. First-pass reports this builds on and does not repeat: `handover/hazem/analysis/agent_A_switch-ssm-gate.md` (mechanism), `agent_C_kernels.md` (the kernels' `z` handling), `agent_D_validation.md`; `docs/hazem_handover.md` 5.A and 6; `docs/sg_one_collective_design.md` 1-2.

Symbols: `H` hidden, `I` intermediate (`d_inner`), `N` = `ssm_state_size` (`d_state`), `R` = `time_step_rank`, `K` = conv kernel, `M` gate ranks, `S` SSM ranks (`TP = M + S`), `w_g = I/M`, `w_s = I/S`. Tokens: `T_d` decode tokens, `T_p` prefill tokens, `T_a = T_d + T_p` real tokens, `T_pad = output.shape[0]` padded rows. "Channel-major" = logical `[channels, tokens]`; I also state the *physical* stride order because the kernels care. Real-model numbers use Mamba-2.8B (`H` 2560, `I` 5120, `R` 160, `N` 16, `K` 4; `use_bias` False, `use_conv_bias` True from its `config.json` in the local HF cache) and Falcon-Mamba-7B (`H` 4096, `I` 8192, `R` 256, `N` 16, `K` 4; bias flags assumed equal to Mamba's, from memory of the HF config, not verified locally).

---

## Executive summary

1. **One block, two roles, one exchange.** SSM rank `s` computes `x = in_proj_x[s](h)` -> conv -> `x_proj` (partial, reduced in the `S`-rank branch group) -> `dt_proj` -> scan with `z=None`, giving ungated `y_s` for channels `[s*w_s, (s+1)*w_s)`; gate rank `g` computes `silu(in_proj_z[g](h))` for channels `[g*w_g, (g+1)*w_g)`. One `torch.distributed.all_to_all_single` over the **TP device group** moves channel-major `[w, T_pad]` slices so that every rank holds `y` and `silu(z)` for exactly its own channels (`mamba_sg.py:103-123`).
2. **Every tensor that crosses the wire is channel-major and contiguous**: `send` is `[w_role, T_pad]` in the activation dtype; the all-to-all splits dim 0 (channels) by `split_sizes`, so each peer's chunk is a contiguous `channels x T_pad` block. Both roles pay one transpose-copy before (`contiguous()`/`roll`/`F.pad`, L104-111) and one after (`gated.transpose(0,1).contiguous()`, L123); the SSM side's scan outputs are also re-laid out by the stock kernel wrappers (`selective_scan_fn` copies `u`, `delta`, `B`, `C` to channel-major, `ops/mamba_ssm.py:776-787`).
3. **The exchange is symmetric by construction**: `split_sizes` is used as both `input_split_sizes` and `output_split_sizes` (L116-117) and is the channel overlap `[max(start, p*w_peer), min(end, (p+1)*w_peer))` with each peer of the other role (L67-72). Because overlap is a symmetric function of the two shards, gate `g` sends to SSM `s` exactly the channels `s` sends back to `g`, in the same order, so `send[c]` and `recv[c]` are the same absolute channel on every rank and `gated = send * recv` (L120) is `y_c * silu(z_c)` for every channel of the rank's own shard. Both roles can therefore run `out_proj` on their shard without any further communication.
4. **Who talks to whom**: 1+1 (TP 2): rank 0 (gate) `split_sizes=[0, I]`, rank 1 (SSM) `[I, 0]`, one `[I, T_pad]` slice each way, no branch groups. 2+2 (TP 4, no rotation): gate `g` (physical `g`) <-> SSM `g` (physical `2+g`), `[I/2, T_pad]` each way, `split_sizes` have a single non-zero entry. 4+4 (TP 8): gate `g` <-> SSM `g` (physical `4+g`), `[I/4, T_pad]`. With rotation the physical ids shift by the mixer index; `peer_order_shift` (L75, 107-111, 121-122) is non-zero only for uneven splits where some but not all peers wrap past `TP`.
5. **`out_proj` is sharded inside a role and replicated across roles.** Each rank runs `RowParallelLinear(reduce_results=False, skip_bias_add=True)` on `[T_pad, w_role]` -> partial `[T_pad, H]`, all-reduces it inside its **own** branch group (L137; none at role size 1), then adds the full bias once (L138-139) and overwrites the whole padded `output` (L140). Completeness: the `S` SSM shards and the `M` gate shards each tile `[0, I)`, so each role group's sum is the full contraction. Identity across roles at 1+1 and 2+2 is bitwise given deterministic GEMMs: the multiplicands are the same bits (one was sent by the other rank), multiplication and the single 2-rank addition are commutative. At 4+4 or uneven splits it is only "close" (inference: the two groups may reduce in different orders/algorithms).
6. **Nothing re-synchronises the residual stream between the gate group and the SSM group.** `MambaDecoderLayer.forward` keeps `residual` per rank (`models/mamba.py:108-116`); the only TP-wide collectives in pure Mamba are the embedding all-reduce at the input and the logits `gather` to TP rank 0 at the output (`logits_processor.py:85-97`, `parallel_state.py:729-735`). The first place the two replicas can differ is the branch all-reduce at `mamba_sg.py:137` (and, in principle, the GEMM at L136); the first place they are *combined* is the logits gather, where rank 0 concatenates vocab shards computed from different replicas. For 1+1/2+2 fp32 this is moot; for bf16 at 4+4 or uneven splits it is a real, untested drift path (inference).
7. **The fp32 "uneven" path** (`mamba_sg.py:125-134`) triggers only when `gate_size != ssm_size` **and** the activation dtype is fp16/bf16: it does `torch.mm(gated, out_proj.weight.T, out_dtype=float32)` (CUDA) and reduces/adds bias in fp32, bypassing `quant_method.apply` (`linear.py:1738` -> `F.linear` for the unquantized method, `layers/utils.py:92-98`) and therefore any quantized weight layout; it doubles the all-reduce bytes; the final `output.copy_` rounds once to the model dtype. Never taken in the committed tests (fp32) nor at 1+1/2+2/4+4.
8. **Padding**: `T_pad` is chosen by the runner (`gpu_model_runner.py:3911-3926`, DP sync L3953-3955; eager/`NONE` mode is unpadded, `cudagraph_dispatcher.py:276-281`); it reaches the mixer as `hidden_states.shape[0]` = `output.shape[0]` (`models/mamba.py:114`). The SSM mixer strips it for the kernels (`hidden_states_BC[..., :num_actual_tokens]`, `mamba_mixer.py:550`) and `project` re-pads `y` with zeros along tokens (`mamba_sg.py:103-104`); the gate rank never strips (`gate.shape[0]` is `T_pad`, `mamba_mixer_gate.py:57`). Padded rows get `0 * silu(z) = 0` on both roles and `bias` after `out_proj`; the runner discards them at `hidden_states[logits_indices]` (`gpu_model_runner.py:4419`). In eager mode `T_pad == T_a` and the pad is a no-op; with piecewise CUDA graphs `T_pad > T_a` and the pad is live; with FULL graphs the attention metadata itself is padded (`pad_attn`, L4254, 4316) so the mixer sees `T_a == T_pad`.
9. **Weight loading per role** is the stock loaders with a per-layer `tp_size/tp_rank` override (`linear.py:284-289, 449-457, 1631-1638`, propagated to `BasevLLMParameter` by `update_param_tp_status`, `linear.py:291-295, 509, 1689` -> `parameter.py:148-154, 220-224`) plus a half-selector for the packed `in_proj` (`mamba_sg.py:152-166`). Gate layers load only `in_proj.*` and `out_proj.*`; `conv1d.*`, `x_proj.*`, `dt_proj.*`, `A_log`, `D` are dropped silently (`models/mamba.py:300-318`). `A`/`D` use a closure that narrows by `conv1d.tp_rank * width` (`mamba_mixer.py:151-158`). Falcon-Mamba's `dt/b/c` norms have no weights (`has_weight=False`, `models/mamba.py:73-74`, `layernorm.py:51-72`) and run after the SSM-group reduce (`mamba_mixer.py:243-249`), so they are unchanged by the split.
10. **Bias**: `in_proj` bias is half-selected and channel-sharded, fused into the GEMM on the owning rank (`linear.py:496-506, 573-576`); `out_proj` bias `[H]` is a full copy on every rank of both roles (RowParallel bias has no `input_dim`, `linear.py:1678-1686, 1700`) and is added once per rank after the role reduce. `dt_proj` bias is sharded and goes to the kernels as fp32 `delta_bias` (`mamba_mixer.py:527-530`).
11. **Memory per rank per layer (bf16, Mamba-2.8B)**: 2+2 SSM 28.2 MB, gate 26.2 MB vs TP-4 20.7 MB; 1+1 SSM 56.4 MB, gate 52.4 MB vs TP-2 41.3 MB. Falcon-Mamba-7B: 2+2 SSM 71.9 MB, gate 67.1 MB vs TP-4 52.7 MB; 1+1 SSM 143.8 MB, gate 134.2 MB vs TP-2 105.4 MB. The whole excess is the replicated `out_proj` (`H*I/role*2` B on gate ranks that stock TP does not pay) plus the SSM rank's wider shards. State per sequence per layer doubles vs stock TP of the same world size (SSM ranks only; gate ranks 0).
12. **Collective bytes per token (bf16)**: all-to-all `(I/role)*2` B each way per rank (Mamba 5 KB at 2+2, 10 KB at 1+1; Falcon 8 KB / 16 KB), `out_proj` all-reduce payload `H*2` B in a role group of size `S`/`M` (none at 1+1), `x_proj` all-reduce `(R+2N)*2` B (384 B / 576 B) in the `S`-rank group, once per prefill/decode sub-batch. Stock TP: `H*2` and `(R+2N)*2` over all `TP` ranks.
13. **3+1 on `I = 5120` dies at config time** (`model.py:1245-1249`); if that check were removed it would die again in `divide()` at every SSM-side linear (`linear.py:457, 1638`), in the state shape (`mamba_utils.py:154, 157`), and the gate rank's `split_sizes` would sum to 5118 against a 5120-row `send` (`mamba_sg.py:58-72`), which torch rejects. The exact line lists for (a) zero-padded and (b) uneven shards are in section 4; (b) needs the all-to-all **unchanged** (it is already uneven-capable) but every `divide`, loader offset, `width`-based formula and the state-shape calculators changed.
14. **Decision points**: 17 rows in section 6, one per weight/state tensor plus the activation-level choices (where the join happens, payload layout, padding, role geometry).
15. **Open questions** (section 7) centre on: the untested uneven path's quantization bypass, the bf16 drift at 4+4, whether the two transpose-copies per role per layer were measured, and whether gate ranks should strip padding before the exchange.

---

## 0. Where the per-role objects come from (so the shapes below are traceable)

- `MambaSGExchange.__init__` (`mamba_sg.py:38-75`): `is_gate = (rank_in_group - rotation) % TP < gate_size` (L44); `tp_size = gate_size if is_gate else ssm_size` (L47); `tp_rank` = logical rank inside the role (L48-52, `parallel_state.py:2103-2120`); `branch_group = get_mamba_branch_group(rotation).device_group if tp_size > 1 else None` (L53-55; groups exist only when `TP > 2`, `parallel_state.py:1829-1850`); `exchange_group = tp_group.device_group` (L45); `uneven = gate_size != ssm_size` (L56); `width = I // tp_size`, `start = tp_rank*width` (L58-60); `split_sizes` and `peer_order_shift` (L62-75).
- SSM rank: `MambaMixerSSM` = `MambaMixer(sg_exchange=...)` (`mamba_mixer_ssm.py:8-12`); constructor passes `tp_size/tp_rank` of the role to `conv1d` (`mamba_mixer.py:96-103`), `in_proj = MambaSGInputProjection(is_gate=False)` (L118-126), `x_proj` with `reduce_results=False` (L129-137), `dt_proj` (L141-149), `A`/`D` sized by `conv1d.output_size_per_partition` (L160-168), `out_proj = sg_exchange.make_out_proj(...)` (L182-184).
- Gate rank: `MambaMixerGate` (`mamba_mixer_gate.py:16-58`): `in_proj = MambaSGInputProjection(is_gate=True, tp_size=M, tp_rank=g)` (L31-39), `out_proj = make_out_proj(...)` (L40-42); not a `MambaBase`, so no `get_kv_cache_spec` (`abstract.py:45-61`) and no state.
- Selection per layer: `models/mamba.py:71-98` (`sg_exchange.is_gate` -> gate class, else SSM class), exchange built per decoder layer with `rotation = layer_index` under `--sg-rotate-roles` (`models/mamba.py:140-152`, `mamba_sg.py:28-36`).

---

## 1. Tensor-shape walkthroughs

### 1.1 Entry: what both roles receive

| tensor | shape | dtype | layout | rank |
|---|---|---|---|---|
| `hidden_states` (post-RMSNorm) | `[T_pad, H]` | model dtype | token-major, contiguous | every TP rank, replicated |
| `output` | `[T_pad, H]` | model dtype | token-major, `torch.empty_like(hidden_states)` (`models/mamba.py:114`) | every rank |
| `attn_metadata[prefix]` (`Mamba1AttentionMetadata`) | scalars `num_prefills`, `num_prefill_tokens`, `num_decodes`, `num_decode_tokens` (`mamba_attn.py:31-35`); `query_start_loc_p [num_prefills+1]` int32 = TP-group-wide `query_start_loc[-num_prefills-1:] - num_decode_tokens` (`mamba_attn.py:492-499`); `has_initial_states_p [num_prefills]` bool = `num_computed_tokens[prefill rows] > 0` (L500-502); `state_indices_tensor_p [num_prefills]` int32 (non-APC: `block_table[:,0]` of the prefill rows, L459-478) or `[num_prefills, max_blocks]` (APC "all"); `state_indices_tensor_d [num_decodes, 1+num_spec]` (L474-477) or `[num_decodes, max_blocks]`; `cu_chunk_seqlen_p`, `last_chunk_indices_p` only under APC (`mamba1_attn.py:47-62`) | | | **SSM ranks only** (built for the attention group that owns the layer); the gate mixer never reads it (`mamba_mixer_gate.py:54-58`) |

Row order inside `hidden_states` is decode rows first, then prefill rows (`reorder_batch_to_split_decodes_and_prefills`, `backends/utils.py:663-703`; `split_decodes_and_prefills`, L564-609). Agent A 7.3 covers why this reorder is forced on gate ranks too; here it matters only because `send` rows on both roles must refer to the same tokens.

### 1.2 SSM rank, op by op (any batch)

`w_s = I/S` (2+2: 2560 / Falcon 4096; 1+1: 5120 / 8192). Physical layout is given because the conv/scan wrappers decide copies by strides.

| # | op (file:line) | output tensor | shape | dtype | layout (logical / physical) |
|---|---|---|---|---|---|
| 1 | `in_proj(hidden_states)[0]` (`mamba_mixer.py:315`; `ColumnParallelLinear.forward` `linear.py:569-587`, bias fused when `use_bias`) | `in_proj` out | `[T_pad, w_s]` | model | token-major, contiguous |
| 2 | `.transpose(-2,-1)` -> `projected_states`; `hidden_states_BC = projected_states`, `gate = None` (L315-319) | `hidden_states_BC` | `[w_s, T_pad]` | model | channel-major view, strides `(1, w_s)` = physically token-major |
| 3 | `conv_weights = conv1d.weight.view(w_s, K)` (L321-323) | | `[w_s, K]` | model | |
| 4 | profile run only (`attn_metadata is None`, L325-331): `project(hidden_states_BC, output, out_proj, T_pad)` — the x-projection stands in for `y` so the collective count matches the gate rank | | | | |
| 5 | `split_batch_to_prefill_and_decode` (L343-352, 540-568): `hidden_states_BC[..., :T_a]` split on dim -1 into `_d` (first `T_d` columns) and `_p` | `hidden_states_BC_d`, `hidden_states_BC_p` | `[w_s, T_d]`, `[w_s, T_p]` | model | views, strides `(1, w_s)`; `gate_d = gate_p = None` (L554-555) |
| 6p | `causal_conv1d_fn(hidden_states_BC_p, conv_weights, conv1d.bias, activation, conv_states=conv_state, has_initial_state, cache_indices=state_indices_tensor_p, query_start_loc=query_start_loc_p, ...)` (L386-401). Wrapper: `x.to(conv_states.dtype)` (no-op if equal), `out = torch.empty_like(x)` (`causal_conv1d.py:543-545`), kernel wants "channel-last" i.e. `x.stride(0)==1` (L563, 620) | `conv_out_p` | `[w_s, T_p]` | conv-state dtype (= model dtype unless `mamba_cache_dtype` set) | channel-major / physically token-major (empty_like preserves strides) |
| 7p | `_ssm_transform(conv_out_p.transpose(-2,-1))` (L403-405, 227-257): `x_proj(x)[0]` partial over this rank's `w_s` input columns (`RowParallelLinear.forward`, `linear.py:1722-1748`, `input_is_parallel=True`, `reduce_results=False`) | `ssm_params` partial | `[T_p, R+2N]` | model | token-major, contiguous |
| 8p | `sg_exchange.reduce(ssm_params)` = `all_reduce` in the `S`-rank branch group (L236-237, `mamba_sg.py:77-79`); no-op when `S == 1` | `ssm_params` full | `[T_p, R+2N]` | model | in place |
| 9p | `torch.split` -> `time_step [T_p,R]`, `B [T_p,N]`, `C [T_p,N]` (L238-242); Falcon: `dt/b/c_layernorm(...contiguous())` (L243-249) | | | model | views of a token-major tensor |
| 10p | `dt_proj(time_step)[0]` (no bias: `skip_bias_add=True`) `.transpose(-2,-1)` (L256) | `discrete_time_step_p` | `[w_s, T_p]` | model | channel-major view of a `[T_p, w_s]` contiguous GEMM output |
| 11p | `time_proj_bias = dt_proj.bias.float()` (L406, 527-530) | | `[w_s]` | fp32 | |
| 12p | `selective_scan_fn(u=conv_out_p, ssm_states=ssm_state, delta=dt_p, A, B_p.T, C_p.T, D.float(), z=None (positional 8th arg `gate_p`), delta_bias, delta_softplus=True, cache_indices=state_indices_tensor_p, has_initial_state, query_start_loc=query_start_loc_p, block_size, ...)` (L409-429). Wrapper copies `u`, `delta` to channel-major contiguous because `stride(-1) != 1` (`ops/mamba_ssm.py:776-779`), `B`, `C` likewise (L782-785) then `unsqueeze(0)` -> `[1, N, T_p]` (L790-795); kernel runs `kHasZ=false`; returns `delta` (L844-845) | `scan_out_p` = ungated `y_p` (+ `D*u`) | `[w_s, T_p]` | model | channel-major, **contiguous** (it is the copied `delta`) |
| 6d | `causal_conv1d_update(hidden_states_BC_d.transpose(0,1), conv_state, conv_weights, bias, activation, conv_state_indices=state_indices_tensor_d, ...)` (L447-456); wrapper: `out = x` **in place** (`causal_conv1d.py:1163`), `x.to(conv_state.dtype)` | `conv_out_d` after `.transpose(0,1)` | `[w_s, T_d]` | conv-state dtype | view, strides `(1, w_s)`; physically the first `T_d` rows of the `in_proj` output buffer, overwritten |
| 7d-10d | second `_ssm_transform(conv_out_d.T)` (L459-461): second `x_proj` GEMM `[T_d, R+2N]`, **second branch all-reduce**, `dt_proj` -> `discrete_time_step_d [w_s, T_d]` view | | | | |
| 11d | `scan_outputs_d = torch.empty_like(hidden_states_BC_d.transpose(0,1))` (L465) | | `[T_d, w_s]` | model | token-major contiguous |
| 12d | `selective_state_update(ssm_state, x=conv_out_d.T [T_d,w_s], dt=dt_d.T [T_d,w_s], A [w_s,N] fp32, B_d [T_d,N], C_d [T_d,N], D [w_s] (model dtype), dt_bias [w_s] fp32, z=None (L475), dt_softplus=True, state_batch_indices=state_indices_tensor_d_input, dst_state_batch_indices=..., out=scan_outputs_d)` (L466-480); the wrapper unsqueezes to `[T_d, 1, w_s]`, `[1, w_s, N]`, `[T_d, 1, N]` (`ops/mamba_ssm.py:543-566`), asserts (L584-604), `HAS_Z` false so `out *= z*sigmoid(z)` (L453-454) is compiled out | `scan_outputs_d` after `.transpose(0,1)` (L481) | `[w_s, T_d]` | model | view, strides `(1, w_s)` |
| 13 | combine (L483-490): `[scan_outputs_d, scan_out_p]` -> `torch.cat(dim=-1)` if both; single tensor if one; `hidden_states_BC[:, :0]` if neither | `scan_outputs_combined` = local `y` | `[w_s, T_a]` | model | mixed: contiguous channel-major after `cat` (both sub-batches) or after prefill-only; a `(1, w_s)`-strided view for decode-only |
| 14 | `sg_exchange.project(scan_outputs_combined, output, out_proj, num_actual_tokens)` (L493-497) — section 2 and 3 | writes `output` | `[T_pad, H]` | model | token-major |

State tensors touched: `conv_state = kv_cache[0]` `[num_blocks, K-1, w_s]` (SD layout, default) or `[num_blocks, w_s, K-1]` (DS, `VLLM_SSM_CONV_STATE_LAYOUT`), transposed to `[num_blocks, w_s, K-1]` for the kernels (L304-308, `mamba_utils.py:27-48, 140-155`); `ssm_state = kv_cache[1]` `[num_blocks, w_s, N]` (L309; dtype `mamba_utils.py:84-96`: model dtype unless `mamba_ssm_cache_dtype` set). Only SSM ranks have them (section 5).

### 1.3 Gate rank, op by op (any batch)

`w_g = I/M` (equal to `w_s` at 1+1, 2+2, 4+4).

| # | op (file:line) | tensor | shape | dtype | layout |
|---|---|---|---|---|---|
| 1 | `in_proj(hidden_states)[0]` (`mamba_mixer_gate.py:55`; z-half shard, bias fused) | | `[T_pad, w_g]` | model | token-major contiguous |
| 2 | `torch.nn.functional.silu(...)` (L55) | `gate` | `[T_pad, w_g]` | model | token-major contiguous (new tensor) |
| 3 | `exchange.project(gate.transpose(0,1), output, out_proj, num_tokens=gate.shape[0] = T_pad)` (L56-58) | `local` | `[w_g, T_pad]` | model | channel-major view, strides `(1, w_g)`; `num_tokens == T_pad` so the pad at `mamba_sg.py:103-104` never fires on gate ranks |

The gate rank does not look at `attn_metadata`, `T_a`, the prefill/decode split or the state. Between step 2 and the all-to-all it blocks in NCCL while SSM ranks run conv, `x_proj` (+reduce), `dt_proj` and the scan.

### 1.4 The three batch types, 2+2 and 1+1

Instances below follow the committed Mamba e2e test (`tests/v1/e2e/general/test_mamba_sg_parallel.py:111-138`: prompts of 3 and 48 tokens, `max_num_batched_tokens=32`, `max_num_seqs=2`, `enforce_eager=True`, fp32). The step schedule is my inference from the scheduler rules (waiting requests admitted in order, chunking at the token budget, decode rows first): step 1 = prefill-only `3 + 29 = 32` tokens; step 2 = mixed (`T_d = 1` for the short prompt, `T_p = 19` remaining chunk of the long one); step 3 = decode-only `B = 2`. Shapes for Mamba-2.8B are in parentheses (`H` 2560, `I` 5120); the e2e model itself has `H` 96, `I` 192, `R` 6, `N` 16.

**(a) Prefill-only, `T_p = T_a = T` tokens of one or several sequences, `T_d = 0`** (instance `T = 32`, 2 sequences, `query_start_loc_p = [0, 3, 32]`, `has_initial_states_p = [False, False]`, `state_indices_tensor_p` = 2 slot ids):

| tensor | 2+2 (TP 4) | 1+1 (TP 2) | dtype | layout | held by |
|---|---|---|---|---|---|
| `hidden_states`, `output` | `[T, H]` (`[32, 2560]`) | same | model | token-major | all 4 / all 2 ranks |
| SSM `in_proj` out / `hidden_states_BC` | `[T, I/2]` / `[I/2, T]` (`[32,2560]`/`[2560,32]`) | `[T, I]` / `[I, T]` (`[32,5120]`/`[5120,32]`) | model | token-major / channel-major view | SSM ranks (phys 2,3) / (phys 1) |
| `hidden_states_BC_p` | `[I/2, T]` | `[I, T]` | model | view `(1, w_s)` | SSM |
| `conv_out_p` | `[I/2, T]` | `[I, T]` | conv dtype | channel-major / phys. token-major | SSM |
| `ssm_params` (partial -> reduced) | `[T, R+2N]` (`[32, 192]`), reduced over the 2-rank SSM branch group | `[T, 192]`, no reduce | model | token-major | SSM |
| `time_step`, `B_p`, `C_p` | `[T,R]`, `[T,N]`, `[T,N]` | same | model | views | SSM |
| `discrete_time_step_p` | `[I/2, T]` | `[I, T]` | model | channel-major view | SSM |
| `A`, `D.float()`, `time_proj_bias` | `[I/2, N]`, `[I/2]`, `[I/2]` | `[I, N]`, `[I]`, `[I]` | fp32 | | SSM |
| scan kernel inputs after wrapper copies | `u`, `delta` `[I/2, T]` contiguous; `B`, `C` `[1, N, T]` | `[I, T]`; `[1, N, T]` | model | channel-major contiguous | SSM |
| `scan_out_p` = `y` | `[I/2, T]` | `[I, T]` | model | channel-major contiguous | SSM |
| `ssm_state` rows written | `[2, I/2, N]` (2 slots) | `[2, I, N]` | state dtype | | SSM |
| gate `gate` | `[T, I/2]` (`[32, 2560]`) | `[T, I]` | model | token-major | gate ranks (phys 0,1) / (phys 0) |
| `send` (both roles) | `[I/2, T]` contiguous | `[I, T]` contiguous | model | channel-major | every rank |
| `recv` | `[I/2, T]` | `[I, T]` | model | channel-major | every rank |
| `gated` -> `.T.contiguous()` | `[I/2, T]` -> `[T, I/2]` | `[I, T]` -> `[T, I]` | model | channel-major -> token-major | every rank |
| `projected` (partial -> reduced in role group) | `[T, H]`, 2-rank all-reduce per role | `[T, H]`, no reduce | model | token-major | every rank |
| `output` after `copy_` | `[T, H]` | same | model | | every rank, identical |

`T_pad == T_a == T` in eager mode, so no pad.

**(b) Decode-only, `B` sequences, `T_d = T_a = B`, `T_p = 0`** (instance `B = 2`, `state_indices_tensor_d` `[2, 1]`):

| tensor | 2+2 | 1+1 | dtype | layout | held by |
|---|---|---|---|---|---|
| `hidden_states`, `output` | `[B, H]` | same | model | token-major | all |
| `hidden_states_BC_d` | `[I/2, B]` | `[I, B]` | model | view `(1, w_s)` | SSM |
| `conv_out_d` (= `hidden_states_BC_d.T` overwritten in place) | `[I/2, B]` view of a `[B, I/2]` buffer | `[I, B]` | conv dtype | phys. token-major | SSM |
| `ssm_params` | `[B, R+2N]` reduced (2-rank) | `[B, R+2N]` | model | token-major | SSM |
| `discrete_time_step_d` | `[I/2, B]` view | `[I, B]` | model | | SSM |
| kernel views | `x`, `dt`, `out` `[B, 1, I/2]`; `A` `[1, I/2, N]`; `B`, `C` `[B, 1, N]`; `D`, `dt_bias` `[1, I/2]` | with `I` | model / fp32 (`A`, `dt_bias`) | | SSM |
| `scan_outputs_d` | `[B, I/2]` contiguous -> `.T` `[I/2, B]` view | `[B, I]` -> `[I, B]` | model | token-major buffer | SSM |
| `scan_outputs_combined` | `[I/2, B]` **non-contiguous** view | `[I, B]` view | model | strides `(1, w_s)` | SSM |
| `send` | `[I/2, B]` contiguous (copy made by `.contiguous()`, L110) | `[I, B]` | model | channel-major | every rank |
| rest as (a) with `T = B` | | | | | |

**(c) Mixed (chunked prefill plus decodes), `T_d` decode rows first, then `T_p` prefill rows** (instance `T_d = 1`, `T_p = 19`, `T_a = 20`; `query_start_loc_p = [0, 19]`, `has_initial_states_p = [True]`, `state_indices_tensor_d` `[1, 1]`, `state_indices_tensor_p` `[1]`):

| tensor | 2+2 | 1+1 | notes |
|---|---|---|---|
| `hidden_states_BC_d`, `hidden_states_BC_p` | `[I/2, 1]`, `[I/2, 19]` | `[I, 1]`, `[I, 19]` | views of columns `[0,1)` and `[1,20)` of `[w_s, 20]` |
| `ssm_params` | `[19, R+2N]` **and** `[1, R+2N]`, each reduced in the SSM branch group (two all-reduces) | two GEMMs, no reduce | `_ssm_transform` is called once per sub-batch (L403, L459) |
| `scan_out_p`, `scan_outputs_d` | `[I/2, 19]` contiguous, `[I/2, 1]` view | `[I, 19]`, `[I, 1]` | |
| `scan_outputs_combined` = `cat([d, p], dim=-1)` | `[I/2, 20]` contiguous | `[I, 20]` | decode columns first (L483 `insert(0, ...)`) matching the row order of `hidden_states` |
| `send`/`recv`/`gated` | `[I/2, 20]` | `[I, 20]` | gate rank's `send` is `silu(z)` for the same 20 rows in the same order |
| `projected`, `output` | `[20, H]` | `[20, H]` | |

Collective count per block in (c): SSM rank at 2+2: 2 branch all-reduces (`x_proj`) + 1 all-to-all + 1 branch all-reduce (`out_proj`) = 4; gate rank: 2; at 1+1: exactly 1 each (the all-to-all).

### 1.5 Padding: where `T_pad` is introduced and stripped

1. Runner: `num_tokens_padded = _pad_for_sequence_parallelism(num_tokens)` (`gpu_model_runner.py:3911`; identity unless SP, L3462-3468) -> `cudagraph_dispatcher.dispatch(...)` -> `batch_descriptor.num_tokens` (L3923-3926; `NONE` mode returns the unpadded count, `cudagraph_dispatcher.py:276-281`) -> DP coordination may raise it (L3953-3955). `input_ids[:num_input_tokens]`, `positions[:num_input_tokens]` with `positions[num_scheduled:num_input].zero_()` (L3589-3600).
2. Attention metadata is built with padded counts only when `pad_attn = cudagraph_mode == FULL` (L4254, 4313-4318; `_build_attention_metadata` L2282-2284, `CommonAttentionMetadata(num_actual_tokens=num_tokens_padded, ...)` L2399-2407). Then `num_prefill_tokens + num_decode_tokens == T_pad` from the mixer's view (padded rows are dummy decode rows). Otherwise the metadata counts are the real `T_a`.
3. Model: `hidden_states` `[T_pad, H]` -> `output = torch.empty_like(hidden_states)` (`models/mamba.py:114`) -> the mixer sees `T_pad = output.shape[0]`.
4. SSM mixer strips: `num_actual_tokens = num_prefill_tokens + num_decode_tokens` (`mamba_mixer.py:341`), `hidden_states_BC[..., :num_actual_tokens]` (L550) -> kernels see `T_a`; `project(..., num_tokens=num_actual_tokens)` (L495).
5. `project` re-pads: `if num_tokens < output.shape[0]: local = F.pad(local, (0, T_pad - T_a))` (`mamba_sg.py:103-104`) — zeros appended along the token dim (last dim of the channel-major `local`), producing a new contiguous `[w_s, T_pad]`.
6. Gate mixer never strips (`num_tokens = gate.shape[0] = T_pad`, `mamba_mixer_gate.py:57`); its padded rows are `silu(in_proj(hidden_states[pad rows]))`, finite garbage.
7. After the exchange, padded rows of `gated` are `0 * finite = 0` on **both** roles (SSM zeros meet gate garbage; gate garbage meets SSM zeros), `projected[pad] = 0 @ W + 0 = 0`, then `+ bias` -> every rank writes `bias` (or 0) into `output[pad rows]` (L140). Stock writes only `output[:num_actual_tokens]` (`mamba_mixer.py:504`).
8. Runner strips at the end: `sample_hidden_states = hidden_states[logits_indices]` (`gpu_model_runner.py:4419`).

Regimes: eager (`enforce_eager=True`, the tested mode) `T_pad == T_a`, pad is a no-op; piecewise CUDA graphs: `T_pad` = capture size > `T_a`, pad live; FULL graphs: `pad_attn` makes `T_a == T_pad`, pad not needed. (All three are inferences from the runner code; only the first was exercised by the committed tests.)

### 1.6 How the Mamba1 metadata feeds the SSM mixer (summary of what matters for the split)

- `reorder_batch_threshold = 1` (`mamba_attn.py:81`); `split_decodes_and_prefills(decode_threshold=1, treat_short_extends_as_decodes=False)` (L410-416) so one-token chunked-prefill rows stay prefills (except the single-token-prefill-with-prior-state promotion at L388-408).
- `query_start_loc_p` is rebased by `- num_decode_tokens` (L492-499) so `hidden_states_BC_p` indexes from 0.
- `state_indices_tensor_{d,p}` are the block-table columns (L459-478); for non-APC modes the SSM state of a sequence is one slot (`[num_decodes, 1]`, `[num_prefills]`), for APC "all" a row of block ids plus `block_idx_*` pointers (L435-457) consumed by the mixer at `mamba_mixer.py:354-380, 436-445`.
- All of this exists only on ranks that own the layer (SSM role for that layer). The gate role's correctness rests on two invariants it cannot check: identical row order of `hidden_states` on all ranks (runner reorder, agent A 7.3-7.4) and identical `T_pad` on all ranks (runner dispatch; the all-to-all would raise on a mismatch, inference).

---

## 2. The exchange (`MambaSGExchange.project`, `mamba_sg.py:96-123`)

### 2.1 Buffer construction (both roles, identical code)

```
local : [w_role, T_a]  (SSM: y, channel-major, contiguous or (1,w)-strided view; gate: silu(z).T, (1,w)-strided view, T_a == T_pad)
L103-104  if T_a < T_pad: local = F.pad(local, (0, T_pad - T_a))        # zeros on the token axis -> new contiguous [w, T_pad]
L107-111  send = local.roll(peer_order_shift, dims=0) if peer_order_shift else local.contiguous()   # [w, T_pad] channel-major contiguous (copy)
L112      recv = torch.empty_like(send)                                   # [w, T_pad], same dtype/device
```

`send` dtype = activation dtype (fp32 in the committed tests, bf16/fp16 in production). Bytes per rank per direction = `w * T_pad * itemsize`.

### 2.2 The call (L113-119)

```
torch.distributed.all_to_all_single(recv, send,
    output_split_sizes=self.split_sizes, input_split_sizes=self.split_sizes,
    group=self.exchange_group)        # exchange_group = get_tp_group().device_group (L45): the stock NCCL TP group, all TP ranks
```

- Splitting is along dim 0 of `send`, i.e. along **channels**; chunk `r` (`split_sizes[r]` rows = `split_sizes[r] * T_pad` contiguous elements) goes to TP rank `r` in group-rank order; `recv` is filled in the same rank order with `split_sizes[r]` rows from rank `r`. PyTorch requires `sum(input_split_sizes) == send.shape[0]` and `sum(output_split_sizes) == recv.shape[0]` (documented contract; `split_sizes` are "split sizes for dim 0"). Both sums equal `w_role` because the peer shards tile `[0, I)`.
- `split_sizes` (computed once, L62-75): indexed by **physical TP rank**; entry for peer `p` of the other role at physical `(first_peer + p) % TP` is `max(0, min(end, (p+1)*w_peer) - max(start, p*w_peer))`; `first_peer = rotation + (gate_size if is_gate else 0)` (L64). Entries for same-role ranks and for self are 0. `wrapped_channels` counts the channels of peers whose physical index wrapped past `TP`; `peer_order_shift = wrapped_channels % width` (L73-75).
- Same `split_sizes` list for input and output: the exchange is **symmetric per pair** (section 2.4).
- Group membership: every TP rank participates in every layer's all-to-all even if its traffic to most ranks is zero (inference about NCCL internals: torch's alltoallv issues one `ncclSend`/`ncclRecv` per non-zero split inside a group call, so at 1+1 this is a single pairwise exchange; the collective still synchronises the whole TP group per layer).

### 2.3 Who sends what to whom

Notation: physical rank -> role(logical rank) : `split_sizes` : channels sent/received. No rotation unless stated. `w` = shard width.

**1+1, TP 2** (`split_sizes` has one non-zero entry; no branch groups since role sizes are 1, `mamba_sg.py:53-55`):

| physical | role | `split_sizes` | sends to | receives from | rows each way |
|---|---|---|---|---|---|
| 0 | gate(0), channels `[0, I)` | `[0, I]` | rank 1: `silu(z)[0:I]` | rank 1: `y[0:I]` | `[I, T_pad]` (Mamba `[5120, T]`) |
| 1 | SSM(0), channels `[0, I)` | `[I, 0]` | rank 0: `y[0:I]` | rank 0: `silu(z)[0:I]` | `[I, T_pad]` |

**2+2, TP 4** (`w = I/2`):

| physical | role | channels | `split_sizes` | partner |
|---|---|---|---|---|
| 0 | gate(0) | `[0, I/2)` | `[0, 0, I/2, 0]` | SSM(0) at 2 |
| 1 | gate(1) | `[I/2, I)` | `[0, 0, 0, I/2]` | SSM(1) at 3 |
| 2 | SSM(0) | `[0, I/2)` | `[I/2, 0, 0, 0]` | gate(0) at 0 |
| 3 | SSM(1) | `[I/2, I)` | `[0, I/2, 0, 0]` | gate(1) at 1 |

Each pair exchanges one `[I/2, T_pad]` slice per direction (Mamba `[2560, T]`, 5,120 B/token bf16). With rotation `r` (per mixer index): gate ranks are physical `{r, r+1} mod 4`, SSM `{r+2, r+3} mod 4`; gate(g) at `(r+g)%4` pairs with SSM(g) at `(r+2+g)%4`; `peer_order_shift` stays 0 because exactly one peer has non-zero channels (`wrapped_channels` is 0 or `w`, and `w % w == 0`). The e2e Jamba test asserts the resulting per-rank state ownership `[[2], [], [0], [0, 2]]` (agent A 3.5b).

**4+4, TP 8** (`w = I/4`): gate(g) at physical `g` <-> SSM(g) at physical `4+g`, `split_sizes[4+g] = I/4` on gate ranks, `split_sizes[g] = I/4` on SSM ranks, `[I/4, T_pad]` each way (Mamba `[1280, T]`, 2,560 B/token). The `out_proj` partials are then reduced in 4-rank branch groups `{0,1,2,3}` and `{4,5,6,7}` (section 3).

**Uneven example (why `roll` exists; CPU-tested only, `test_mamba_sg_parallel.py:21-69`)**: 1+2 at TP 3, `I = 12`, rotation 1: gate at physical 1 (width 12), SSM(0) at physical 2 (channels `[0,6)`), SSM(1) at physical `(1+1+1) % 3 = 0` — wrapped. Gate `split_sizes = [6, 0, 6]`: physical order puts SSM(1)'s channels `[6,12)` **first**, so `peer_order_shift = 6 % 12 = 6` and `send = local.roll(6, dims=0)` moves channels `[6,12)` to rows `[0,6)`; after the product `gated.roll(-6)` restores channel order (L121-122). For even splits this machinery is dead.

### 2.4 Why the result lets both roles compute the product for their own channels

Let gate `g` own `G = [g*w_g, (g+1)*w_g)` and SSM `s` own `Sx = [s*w_s, (s+1)*w_s)`; `O(g,s) = G ∩ Sx` (an interval). Four facts, all from L58-75 and L113-120:

1. `split_sizes_g[phys(s)] = |O(g,s)|` and `split_sizes_s[phys(g)] = |O(g,s)|` — the overlap formula is symmetric in the two shards, so the number of rows `g` sends to `s` equals the number `s` sends to `g`. Hence `output_split_sizes` on one side equals `input_split_sizes` on the other for every pair, which is exactly the contract that makes a single all-to-all call consistent across the group.
2. Within `send`, rows are the rank's channels in ascending absolute order (after the `roll`, which only matters when physical peer order differs from channel order). The all-to-all cuts `send` into consecutive chunks in physical rank order; because peers of the other role appear in physical order = ascending channel order (restored by `roll` when wrapping), the chunk destined to `s` is precisely the rows for channels `O(g,s)`.
3. `recv` is filled in the same physical order with the same split sizes, so `recv` rows `[off, off+|O|)` hold what `s` sent, and `s` sent its rows for channels `O(g,s)` in ascending order (by the same argument on its side). Therefore `recv[c]` and `send[c]` refer to the **same absolute channel** for every row `c`.
4. The peer shards tile `[0, I)` (equal widths `I/peer_size`), so `∪_s O(g,s) = G`: every channel of the rank's own shard is covered exactly once, no channel is missing or duplicated.

Hence after the call, gate `g` holds `silu(z)_G` (its `send`) and `y_G` (its `recv`); SSM `s` holds `y_Sx` and `silu(z)_Sx`. `gated = send * recv` (L120) is `y_c * silu(z_c)` on both — the same bits on both sides of each pair, since multiplication is commutative and the factors are the identical bit patterns that were transmitted. This is what the design buys compared with the July P2P send and the Nov-1 all-gather: the collective delivers to each rank *only* the other-role factor for the channels it already owns, in the same layout it already holds, so the join and `out_proj` need neither a gather nor a broadcast.

### 2.5 Copies and allocations per rank per layer inside `project`

`F.pad` (SSM, only if `T_a < T_pad`) or `.contiguous()`/`roll` (always a copy, since `local` is `(1, w)`-strided on gate ranks and in the decode-only SSM case; a no-op copy only when `cat`/prefill already produced contiguous `y`): 1 x `[w, T_pad]`; `recv`: 1 x `[w, T_pad]`; `gated`: 1 x `[w, T_pad]`; `gated.T.contiguous()`: 1 x `[T_pad, w]`; `projected`: `[T_pad, H]`. None are preallocated; all are eager allocations inside the opaque `mamba_mixer` custom op (`mamba_mixer.py:571-595`) — relevant for CUDA-graph capture (agent 3/6) but not for correctness.

---

## 3. The `out_proj` path and the replica argument

### 3.1 Even path (L135-140), both roles

```
L123  gated = gated.transpose(0,1).contiguous()            # [T_pad, w_role], token-major
L136  projected, bias = out_proj(gated)                     # RowParallelLinear.forward (linear.py:1722-1748): input_is_parallel -> no split;
                                                            # bias_ = None (skip_bias_add) -> quant_method.apply(layer, x, None) = F.linear(x, W[H, w]) (layers/utils.py:92-98)
                                                            # reduce_results=False -> no all-reduce; returns (partial [T_pad, H], self.bias [H] or None)
L137  self.reduce(projected)                                # all_reduce(SUM) in the role's branch group if role size > 1 (mamba_sg.py:77-79), in place
L138  projected.add_(bias)                                  # once per rank, after the reduce
L140  output.copy_(projected)                               # whole padded buffer
```

### 3.2 Completeness and identity (what the code guarantees)

- **Complete on every rank.** `out = Σ_{c<I} gated[:, c] W[:, c] + b`. SSM rank `s` computes the partial over `Sx`; the `S` shards tile `[0, I)` (`divide(I, S)` at `linear.py:1638`, loader narrow `linear.py:1700-1703` / `parameter.py:220-224` by `tp_rank * shard_size`), so the branch all-reduce over the `S` ranks yields the full sum; identically for the `M` gate shards. No term is missing or counted twice because each role group covers each channel exactly once, and the two groups never reduce into each other.
- **Identical across roles — the argument, by configuration.**
  - 1+1: both ranks hold `gated` for all `I` channels with identical bits (section 2.4), the same `W` (both load the full `[H, I]`), the same GEMM shape -> identical `projected` given a deterministic GEMM for identical inputs on identical hardware (inference: cuBLAS heuristics are shape/dtype/device-driven); no reduce; same bias. Bitwise equal.
  - 2+2: `partial_gate(g) == partial_ssm(g)` bitwise for `g = 0, 1` (same `gated` bits, same `W` slice, same shape); each 2-rank all-reduce performs a single addition `p0 + p1` whose operands are the same two bit patterns on both groups; IEEE addition is commutative, so the sums are bitwise equal whatever NCCL's protocol (inference: assuming NCCL does not convert bf16 through a different intermediate on one path). Then `+ bias` identical. So `output` is bitwise identical on all four ranks.
  - 4+4 (and any role size >= 3): the multiset of partials is identical in both groups, but a 4-rank reduction has a reduction order chosen by NCCL (ring/tree, chunking), and the two branch groups live on different physical GPUs and possibly different link types, so the association may differ -> bf16/fp16 results may differ in the last ulp (inference). fp32 narrows but does not remove this.
  - Uneven (`M != S`): the shard boundaries differ, so the *partials themselves* differ (different groupings of the same products); the code answers with the fp32 path (3.3). The replicas are then equal up to fp32 summation-order noise and a single final rounding, not bitwise.
- The gate-rank `out_proj` is therefore not a "second copy for convenience": it is what makes the block output appear on gate ranks without a broadcast (the July design's third communication step). The price is the replicated `H x I` weight across roles (section 5.5).

### 3.3 The fp32 uneven path (L125-134)

- **Trigger:** `self.uneven and gated.dtype in (torch.float16, torch.bfloat16)` (L127), `uneven = gate_size != ssm_size` (L56). So: 1+2, 2+1, 1+3 ... in half precision. Never for fp32 models (the committed e2e tests), never for 1+1/2+2/4+4.
- **Computes:** CUDA: `projected = torch.mm(gated, out_proj.weight.T, out_dtype=torch.float32)` (L129) — bf16 inputs, fp32 output `[T_pad, H]`; other platforms: `F.linear(gated.float(), out_proj.weight.float())` (L131-133). `bias = out_proj.bias` (L134). Then L137 all-reduces **fp32** (double the bytes of the even path), L138 adds the bf16 bias into fp32, L140 `output.copy_` rounds once to the model dtype.
- **Bypasses:** `out_proj.quant_method.apply` (`linear.py:1738`) and whatever `process_weights_after_loading` did to `out_proj.weight`. For the unquantized method this is numerically the same GEMM with an fp32 epilogue (`F.linear` vs `torch.mm`), so it is safe. For any quantized `out_proj` (FP8/INT4/Marlin-packed weights, scales), `out_proj.weight` is not a dense `[H, w]` model-dtype matrix and the path is wrong or raises (inference; no test covers it).
- **Purpose (from the comment L125-126):** different shard boundaries give different rounding in the branch-local sums; accumulating in fp32 keeps the two replicas close. It is an approximation, not a synchronisation.

### 3.4 Residual-stream synchronisation: there is none

- `MambaDecoderLayer.forward` (`models/mamba.py:102-116`): `hidden_states, residual = self.norm(hidden_states, residual)` (fused add + RMSNorm, per rank), `output = empty_like`, `self.mixer(hidden_states, output)`, returns `(output, residual)`. `MambaModel.forward` loops the layers and applies `norm_f(hidden_states, residual)` (L186-194). No collective touches `residual` or `hidden_states` outside the mixer.
- Collectives outside the mixer in pure Mamba: embedding all-reduce (input only) and the LM-head logits `gather` to TP rank 0 (`logits_processor.py:85-97` -> `tensor_model_parallel_gather(dst=0)`, `communication_op.py:31-35`, `parallel_state.py:729-735`). In Jamba, attention `o_proj` and MoE all-reduces produce identical *outputs* on all ranks, but they consume per-rank inputs and the per-rank `residual` keeps whatever difference existed (inference; agent 4's slice).
- **Where the two copies could diverge in low precision, in order of first opportunity:** (i) `mamba_sg.py:136` if the GEMM is not bitwise reproducible across ranks (same shape/dtype/device type: normally reproducible, inference); (ii) `mamba_sg.py:137` for role size >= 3 (reduction order) or uneven splits (different partials, fp32 path); (iii) `mamba_sg.py:140` the final rounding when (ii) produced values straddling a bf16 rounding boundary. Once `output` differs, `residual` differs on the next layer (`models/mamba.py:112`), the SSM side's `x`, `dt`, `B`, `C` and **state** are computed from the SSM replica while `silu(z)` comes from the gate replica, and nothing pulls them back together; the first place the two replicas are combined is the logits gather on rank 0 (vocab shards from different replicas). No test checks this (both GPU tests are fp32, 1+1 and 2+2, where the argument in 3.2 makes the replicas bitwise equal).

---

## 4. What breaks at 3+1 on `I = 5120` (and what (a) zero-padded or (b) uneven shards would touch)

`5120 // 3 = 1706`, `3 * 1706 = 5118`, remainder 2.

### 4.1 Failure sequence as the code stands

1. `ModelConfig.verify_with_parallel_config` (`vllm/config/model.py:1237-1249`): `intermediate_size % ssm_size` is 2 -> `ValueError("Mamba's intermediate size must be divisible by both the SSM and gate tensor-parallel sizes.")`. Nothing else runs.
2. If (1) were deleted, at layer construction on SSM ranks: `ColumnParallelLinear.__init__` `divide(output_size=I, tp_size=3)` (`linear.py:457`) -> `ensure_divisibility` assertion (`distributed/utils.py:60-64`) for `conv1d` (`mamba_mixer.py:96-103`), then (unreached) `in_proj` (L118-126), `dt_proj` (L141-149); `RowParallelLinear.__init__` `divide(input_size=I, 3)` (`linear.py:1638`) for `x_proj` (L129-137) and `out_proj` (`mamba_sg.py:84-94`).
3. `MambaSGExchange.__init__` itself does not assert: `width = 5120 // 3 = 1706` (L58); gate rank (width 5120) computes overlaps with SSM shards `[0,1706)`, `[1706,3412)`, `[3412,5118)` -> `split_sizes` sum 5118 != `send.shape[0]` 5120 -> `all_to_all_single` raises on the gate rank (torch split-size contract); SSM rank 2 would own `[3412, 5118)` and channels 5118-5119 would be nobody's.
4. State: `mamba1_state_shape` `divide(I, 3)` (`mamba_utils.py:154, 157`), reached from `MambaMixer.get_state_shape` (`mamba_mixer.py:515-521`) and from `get_mamba_state_shape_from_config` (`models/mamba.py:276-282`, used by the platform for the page size).
5. Loaders assume equal shards: `start_idx = tp_rank * shard_size` (`linear.py:550-551, 1702-1703`; `parameter.py:150-151, 222-223`), `A`/`D` `narrow(0, conv1d.tp_rank * width, width)` (`mamba_mixer.py:152-155`).

### 4.2 Every divisibility assumption in the slice (one line each)

| where | assumption |
|---|---|
| `config/model.py:1245` | `I % gate_size == 0 and I % ssm_size == 0` (the fence) |
| `linear.py:457` (`ColumnParallelLinear`), `:462` (merged, unused under SG), `:1638` (`RowParallelLinear`) | `divide(size, tp_size)` exact |
| `linear.py:549-551`, `:1701-1703`; `parameter.py:149-151`, `:221-223` | shard `r` starts at `r * shard_size`, all shards equal |
| `mamba_mixer.py:152-155` | `A`/`D` shard `r` = `[r*width, (r+1)*width)` with `width = param.shape[0]` |
| `mamba_mixer.py:160` | `local_width = conv1d.output_size_per_partition` sizes `A`, `D` |
| `mamba_sg.py:58-60` | `width = I // tp_size`, `start = tp_rank * width` |
| `mamba_sg.py:63, 68-69` | `peer_width = I // peer_size`; peer `p` owns `[p*peer_width, (p+1)*peer_width)` |
| `mamba_sg.py:75` | `peer_order_shift = wrapped_channels % width` |
| `mamba_sg.py:112` | `recv = empty_like(send)`: bytes in == bytes out (true for any tiling, equal or not) |
| `mamba_utils.py:154, 157` | `divide(I, tp_world_size)` for conv and temporal state |
| `models/mamba.py:276-282` | page-size planning with `tensor_parallel_ssm_size` and the same calculator (one shape for all SSM ranks) |

### 4.3 (a) Zero-padded shards (SSM side padded to `I_pad = ceil(I/S) * S`; gate side unchanged or padded likewise)

Lines that would have to change (no implementation here):

- `config/model.py:1245-1249`: replace the exact-divisibility check with the padded-size computation (and still require `I % M == 0` unless the gate is padded too).
- `mamba_sg.py:58-75`: `width = I_pad / S` on SSM ranks; `start/end` clamped to `I` for the last rank; overlaps `hi = min(end, (p+1)*peer_width, I)`; the padded tail channels must get `split_sizes` 0 (they have no gate partner) and must be excluded from `send` or zero-filled in `recv`: L103-111 (`send` must be the real channels only, or `recv` zeroed for the tail so `gated` is 0 there), L120-123 unchanged otherwise.
- `mamba_mixer.py:96-103, 118-126, 141-149` (`conv1d`, `in_proj`, `dt_proj`): `output_size=I_pad`; `linear.py:457` then divides exactly, but the loaders `linear.py:549-551` / `parameter.py:149-154` must narrow with a clamp and zero-fill the tail (the last rank's `loaded_weight.narrow` would otherwise run past `I`); the bias loader (`linear.py:496-506`) likewise.
- `mamba_mixer.py:129-137` (`x_proj`) and `mamba_sg.py:84-94` (`out_proj`): `input_size=I_pad`; row loaders `linear.py:1701-1703` / `parameter.py:221-224` with clamp + zero columns (zero weight columns make the padded channels inert in both contractions).
- `mamba_mixer.py:151-168` (`A`, `D`, `dt_proj.bias`): padded entries need neutral values (`D = 0`, `dt_bias = 0`, any finite `A`), so the scan's padded channels produce `y = 0` from `u = 0` (zero `in_proj` rows + zero conv weights/bias give `u = silu(0) = 0`... only if the conv bias tail is also 0).
- `mamba_utils.py:154, 157` and `models/mamba.py:276-282`: state width `I_pad / S` (state for padded channels is dead memory).
- `mamba_sg.py:143-166` (`_branch_weight`): still selects the half by `2 * output_size`; with `output_size = I_pad` the equality `shape[0] == 2*I_pad` fails -> compare against `2 * I` instead.
- Validation of the gate side if padded as well: the gate's `send` rows for padded channels must likewise be excluded.

### 4.4 (b) Uneven shards with an uneven all-to-all (widths `w_r = I // S + (r < I % S)`)

- The all-to-all **needs no change**: `input_split_sizes`/`output_split_sizes` are already per-peer lists (L116-117) and `recv = empty_like(send)` holds because each channel is owned by exactly one peer (`Σ_p |O(r,p)| = w_r`).
- `mamba_sg.py:58-60`: `start/end` from prefix sums of `w_r`; L63, 68-69: peer boundaries from the peer role's prefix sums; L75: `peer_order_shift = wrapped_channels` (the `% width` becomes unnecessary; `wrapped_channels < width` always); L56 `uneven` would now also be true for equal role sizes with uneven internal shards only if boundaries differ between roles — it needs redefining as "shard boundaries differ between roles" (and the fp32 path's quantization bypass, 3.3, then matters for bf16 models).
- `linear.py:457, 1638`: `divide(...)` -> per-rank partition sizes passed in (a new `output_size_per_partition`/`input_size_per_partition` override), and `linear.py:549-551, 1701-1703` + `parameter.py:149-154, 221-224`: shard offset = prefix sum, not `tp_rank * shard_size` (this is the invasive part: `BasevLLMParameter` only knows `tp_rank/tp_size`, `parameter.py:65-66`, set by `update_param_tp_status`, `linear.py:291-295`).
- `mamba_mixer.py:152-155`: `A`/`D` loader offset = prefix sum; L160 `local_width` per rank (already follows `conv1d.output_size_per_partition`).
- `mamba_utils.py:146-159`: per-rank `tp_world_size` cannot express it; needs `(width, state_size, conv_kernel)` per rank; `MambaMixer.get_state_shape` (`mamba_mixer.py:515-521`) passes its own width; `models/mamba.py:276-282` (platform page size) must use the **maximum** width or the scheduler plans with a too-small page (agent 3's slice: `kv_cache_utils` assumes one `MambaSpec` page size per group across workers).
- `config/model.py:1245-1249`: drop or weaken the fence.
- Rotation (`mamba_sg.py:64-75`, `parallel_state.py:2103-2120`): unchanged in logic, but the per-layer `tp_rank` now selects a per-rank width, so weight memory differs by layer and rank.

---

## 5. Weight loading per role

### 5.1 Name mapping and the gate-layer filter

- Checkpoint names (HF Mamba): `backbone.layers.{i}.mixer.{in_proj,conv1d,x_proj,dt_proj,out_proj}.{weight,bias}`, `A_log`, `D`. `hf_to_vllm_mapper` renames `.A_log` -> `.A` (`models/mamba.py:202`). Falcon-Mamba adds no mixer weights (norms are weightless, 5.4). Jamba (agent A 6.2, `jamba.py:428-455`) applies the same filter on `layers.{idx}.mamba.*` and loads `dt_layernorm/b_layernorm/c_layernorm.weight` on SSM ranks only.
- `MambaForCausalLM.load_weights` (`models/mamba.py:298-318`): `gate_layers = {"backbone.layers.{i}" | isinstance(layer.mixer, MambaMixerGate)}` (per layer, so rotation is honoured); `gate_weights()` yields a tensor iff the layer is not a gate layer **or** the part after `.mixer.` starts with `in_proj.`/`out_proj.`. Everything else for gate layers is dropped silently and is not reported as missing (agent A risk 11). `AutoWeightsLoader` then dispatches by parameter name.

### 5.2 What each role loads, tensor by tensor

Loader path: "v2" = `weight_loader_v2` -> `BasevLLMParameter.load_{column,row}_parallel_weight` (`linear.py:489-493, 1666-1670`; `UnquantizedLinearMethod` is in `WEIGHT_LOADER_V2_SUPPORTED`, `linear.py:48-49`; `parameter.py:148-154, 220-224`, using `param.tp_rank/tp_size` copied from the layer by `update_param_tp_status`, `linear.py:291-295, 509, 1689`); "v1" = the layer's `weight_loader` (`linear.py:538-559, 1691-1711`). `MambaSGInputProjection` wraps both with `_branch_weight` (`mamba_sg.py:152-166`): `if loaded.shape[0] == 2*I: loaded = loaded.narrow(0, I if is_gate else 0, I)`.

| checkpoint tensor (shape) | SSM rank `s` (role size `S`) | gate rank `g` (role size `M`) | stock TP rank `r` |
|---|---|---|---|
| `in_proj.weight [2I, H]` | `MambaSGInputProjection(is_gate=False)` -> `[I/S, H]` = rows `[s*I/S, (s+1)*I/S)` of the **x-half**; v2 after half-select | `[I/M, H]` = rows `[I + g*I/M, I + (g+1)*I/M)` (**z-half**); v2 after half-select | `MergedColumnParallelLinear` `[2I/TP, H]`: `[I/TP]` of x **and** `[I/TP]` of z (`mamba_mixer.py:111-116`, base) |
| `in_proj.bias [2I]` (if `use_bias`) | `[I/S]` x-half shard, v1 (`linear.py:496-506`) after half-select (bias also has `shape[0] == 2I`) | `[I/M]` z-half shard | `[2I/TP]` |
| `conv1d.weight [I, 1, K]` | `ColumnParallelLinear(K, I, tp_size=S, tp_rank=s)` -> param `[I/S, K]` unsqueezed to `[I/S, 1, K]` (`mamba_mixer.py:96-108`); v2 narrow on dim 0 | **skipped** | `[I/TP, 1, K]` |
| `conv1d.bias [I]` | `[I/S]` v1 narrow | skipped | `[I/TP]` |
| `x_proj.weight [R+2N, I]` | `RowParallelLinear(I, R+2N, reduce_results=False)` -> `[R+2N, I/S]` = input columns `[s*I/S, ...)`, v2 row narrow | skipped | `[R+2N, I/TP]` with TP all-reduce |
| `dt_proj.weight [I, R]` | `[I/S, R]` v2 column narrow | skipped | `[I/TP, R]` |
| `dt_proj.bias [I]` | `[I/S]` v1 narrow; consumed as fp32 `delta_bias` | skipped | `[I/TP]` |
| `A_log [I, N]` -> `A` | `A_weight_loader`: `-exp(loaded.float())` then `narrow(0, conv1d.tp_rank*width, width)` -> `[I/S, N]` fp32 (`mamba_mixer.py:151-167, 171`) | skipped | `[I/TP, N]` |
| `D [I]` | `narrow(0, s*width, width)` -> `[I/S]`, stored in the default dtype at construction (model dtype under `set_default_torch_dtype`, `model_loader/base_loader.py:53`), used as `.float()` in prefill and as-is in decode | skipped | `[I/TP]` |
| `out_proj.weight [H, I]` | `make_out_proj` -> `RowParallelLinear(I, H, tp_size=S, tp_rank=s)` -> `[H, I/S]` columns `[s*I/S, ...)`, v2 row narrow | `[H, I/M]` columns `[g*I/M, ...)` | `[H, I/TP]` |
| `out_proj.bias [H]` (if `use_bias`) | full `[H]` (bias has `output_dim` only, no `input_dim` -> no narrow, `linear.py:1678-1686, 1700`) | full `[H]` | full `[H]`, added on TP rank 0 before the all-reduce (`linear.py:1737`) |
| Falcon `dt/b/c_layernorm` | no parameters (`has_weight=False`) | not constructed | no parameters |
| Jamba `dt/b/c_layernorm.weight` (`[R]`, `[N]`, `[N]`) | full copy (replicated; the input is the reduced full `[T, R]`/`[T, N]`) | skipped (filter) | full copy |

### 5.3 Bias handling in the forward

- `in_proj` bias: `ColumnParallelLinear.forward` fuses `bias` into the GEMM when `skip_bias_add=False` (`linear.py:573-576`); each rank adds exactly its channel shard of its half. Correct by construction: channel-sharded outputs need their own bias slice.
- `dt_proj` bias: `skip_bias_add=True` (`mamba_mixer.py:145`) so the GEMM output is bias-free; the fp32 bias goes to the kernels as `delta_bias`/`dt_bias` (`mamba_mixer.py:406, 418, 462, 474, 527-530`), where it is added before softplus — unchanged from stock.
- `out_proj` bias: `skip_bias_add=True, reduce_results=False` (`mamba_sg.py:88-90`; the combination is what `linear.py:1672-1676` requires). `forward` passes `bias_=None` to the GEMM (`linear.py:1737`) and returns the bias; `project` adds it **once per rank after the role reduce** (`mamba_sg.py:138-139`). Every rank of both roles adds it to its own replica; no rank-0 special case. In stock TP only rank 0 fuses it before the all-reduce.
- Padding rows receive the bias (`output.copy_` of `0 @ W + b`, L140).

### 5.4 Falcon-Mamba norms; `A`, `D`, `dt_proj` on gate ranks

- `MambaDecoderLayer` passes `use_rms_norm=self.is_falcon_mamba, rms_norm_has_weight=not self.is_falcon_mamba, rms_norm_eps=config.mixer_rms_eps` (`models/mamba.py:73-74, 88-90`); the mixer builds `RMSNorm(R or N, eps, has_weight=False)` (`mamba_mixer.py:186-214`); with `has_weight=False` no parameter is registered (`layernorm.py:51-72`). They are applied in `_ssm_transform` **after** the SSM-group reduce (`mamba_mixer.py:236-249`) on the full `[T_sub, R]`, `[T_sub, N]`, `[T_sub, N]`, so every SSM rank normalises the same reduced vectors — identical to stock, where the norms follow the TP all-reduce. Gate ranks do not construct them (`MambaMixerGate` has no `_ssm_transform`), which is correct because the gate path never touches `dt/B/C`.
- `A`, `D`, `dt_proj`, `conv1d`, `x_proj` do not exist on gate ranks for the layers where the rank is gate (`MambaMixerGate.__init__`, `mamba_mixer_gate.py:19-47`, creates only `in_proj` and `out_proj`); the checkpoint entries are filtered (5.1). Under rotation a rank holds them for the layers where it is SSM and not for the others.

### 5.5 Memory per rank per layer (bytes), bf16 weights, `A` fp32, `D` bf16; computed, not measured

Mamba-2.8B (`H` 2560, `I` 5120, `R` 160, `N` 16, `K` 4, `R+2N = 192`; `use_bias=False`, so no `in_proj`/`out_proj` bias):

| config | rank | `in_proj` | `conv1d` (w+b) | `x_proj` | `dt_proj` (w+b) | `A` | `D` | `out_proj` | **total** |
|---|---|---|---|---|---|---|---|---|---|
| 2+2 (TP 4) | SSM | 13,107,200 | 25,600 | 983,040 | 824,320 | 163,840 | 5,120 | 13,107,200 | **28,216,320** (28.2 MB) |
| 2+2 | gate | 13,107,200 | 0 | 0 | 0 | 0 | 0 | 13,107,200 | **26,214,400** (26.2 MB) |
| stock TP 4 | any | 13,107,200 | 12,800 | 491,520 | 412,160 | 81,920 | 2,560 | 6,553,600 | **20,661,760** (20.7 MB) |
| 1+1 (TP 2) | SSM | 26,214,400 | 51,200 | 1,966,080 | 1,648,640 | 327,680 | 10,240 | 26,214,400 | **56,432,640** (56.4 MB) |
| 1+1 | gate | 26,214,400 | 0 | 0 | 0 | 0 | 0 | 26,214,400 | **52,428,800** (52.4 MB) |
| stock TP 2 | any | 26,214,400 | 25,600 | 983,040 | 824,320 | 163,840 | 5,120 | 13,107,200 | **41,323,520** (41.3 MB) |
| 4+4 (TP 8) | SSM / gate / TP 8 | | | | | | | | 14,108,160 / 13,107,200 / 10,330,880 |

Falcon-Mamba-7B (`H` 4096, `I` 8192, `R` 256, `N` 16, `R+2N = 288`):

| config | rank | `in_proj` | `conv1d` | `x_proj` | `dt_proj` | `A` | `D` | `out_proj` | **total** |
|---|---|---|---|---|---|---|---|---|---|
| 2+2 | SSM | 33,554,432 | 40,960 | 2,359,296 | 2,105,344 | 262,144 | 8,192 | 33,554,432 | **71,884,800** (71.9 MB) |
| 2+2 | gate | 33,554,432 | 0 | 0 | 0 | 0 | 0 | 33,554,432 | **67,108,864** (67.1 MB) |
| stock TP 4 | any | 33,554,432 | 20,480 | 1,179,648 | 1,052,672 | 131,072 | 4,096 | 16,777,216 | **52,719,616** (52.7 MB) |
| 1+1 | SSM | 67,108,864 | 81,920 | 4,718,592 | 4,210,688 | 524,288 | 16,384 | 67,108,864 | **143,769,600** (143.8 MB) |
| 1+1 | gate | 67,108,864 | 0 | 0 | 0 | 0 | 0 | 67,108,864 | **134,217,728** (134.2 MB) |
| stock TP 2 | any | 67,108,864 | 40,960 | 2,359,296 | 2,105,344 | 262,144 | 8,192 | 33,554,432 | **105,439,232** (105.4 MB) |

Over 64 layers: Mamba-2.8B 2+2 SSM 1.81 GB / gate 1.68 GB vs TP-4 1.32 GB; 1+1 3.61 / 3.36 GB vs TP-2 2.64 GB. Falcon 2+2 4.60 / 4.30 GB vs TP-4 3.37 GB; 1+1 9.20 / 8.59 GB vs TP-2 6.75 GB. The gap to stock is `H*I/role*2` B of replicated `out_proj` per layer plus the SSM rank's `(S/TP)`-times wider x-side shards; the gate rank's `in_proj` half-shard happens to equal the stock rank's merged shard (`I/M*H` vs `2I/TP*H` with `M = TP/2`).

State per sequence-block per layer (bf16 model dtype, `mamba_ssm_cache_dtype=auto`; `MambaSpec.page_size_bytes` = Σ prod(shape)·itemsize, `kv_cache_interface.py:707-714`): Mamba 2+2 SSM conv 15,360 + ssm 81,920 = 97,280 B (TP-4: 48,640); 1+1: 194,560 (TP-2: 97,280); Falcon 2+2: 155,648 (TP-4: 77,824); 1+1: 311,296 (TP-2: 155,648); gate ranks 0. With rotation each rank holds state for `S/TP` of the layers (agent A 7).

Per-token collective payloads (bf16): all-to-all `(I/role)*2` B per direction per rank: Mamba 5,120 (2+2), 10,240 (1+1), 2,560 (4+4); Falcon 8,192 / 16,384 / 4,096. `out_proj` branch all-reduce payload `H*2` B (5,120 / 8,192) in a group of `S` resp. `M` ranks (absent at 1+1; fp32 = double on the uneven path). `x_proj` branch all-reduce `(R+2N)*2` B (384 / 576) per sub-batch in the `S`-rank group. Stock TP: all-reduce payloads `H*2` and `(R+2N)*2` over `TP` ranks.

---

## 6. Decision points

Format: `DP-<n> | what is decided | where (file:line) | rule or constraint enforcing it | alternatives the code could support | cost terms (weight bytes per rank, collective bytes and group size, state) | what changing it would touch`. Byte figures are Mamba-2.8B bf16 at 2+2 unless stated.

DP-1 | `in_proj.weight` is cut into the x-half (SSM role) and the z-half (gate role), each column-sharded inside its role: SSM `s` holds rows `[s*I/S,(s+1)*I/S)` of the first `I` rows, gate `g` rows `[I+g*I/M, I+(g+1)*I/M)`; shape `[I/role, H]` | `mamba_sg.py:143-166` (half select), `mamba_mixer.py:118-126`, `mamba_mixer_gate.py:31-39`; stock shard `linear.py:449-457, 549-551`, `parameter.py:148-154` | `divide(I, role_size)` (`linear.py:457` -> `distributed/utils.py:60-64`); half select needs `loaded.shape[0] == 2*I` (`mamba_sg.py:153`); fence `model.py:1245-1249` | x-half replicated on SSM ranks (Nov-1 design) by passing `tp_size=1` for `in_proj`/`conv1d`/`x_proj`; zero-padded or uneven shards (section 4) | 13.1 MB per rank both roles (26.2 MB at 1+1); no collective | `split_sizes` geometry (`mamba_sg.py:58-75`), conv/x_proj/dt_proj/A/D/out_proj/state shards must stay channel-aligned with it
DP-2 | `in_proj.bias` (if present) follows DP-1 exactly and is fused into the owning rank's GEMM | `linear.py:496-506, 573-576`; `mamba_sg.py:158-161` (same half select) | same as DP-1 | none needed | `I/role*2` B | nothing beyond DP-1
DP-3 | `conv1d.weight` `[I/S,1,K]` channel-sharded on SSM ranks only | `mamba_mixer.py:96-108`; filter `models/mamba.py:300-318` | `divide(I,S)`; v2 narrow by `tp_rank*shard` | replicate on SSM ranks (Nov-1) | 20 KB; none | conv state width (DP-13)
DP-4 | `conv1d.bias` `[I/S]` sharded, applied inside the conv kernels | `mamba_mixer.py:99, 389, 451` | as DP-3 | — | 5 KB | —
DP-5 | `x_proj.weight` `[R+2N, I/S]` input-sharded over SSM ranks; the full contraction is completed by an all-reduce in the SSM **branch** group, once per prefill/decode sub-batch | `mamba_mixer.py:129-137` (`reduce_results=False`), `235-237`; `mamba_sg.py:77-79`; groups `parallel_state.py:1829-1850` | `divide(I,S)` (`linear.py:1638`); branch group exists only when `TP > 2` and role size > 1 (`mamba_sg.py:53-55`) | replicate `x_proj` on SSM ranks (needs full `x`: Nov-1); build the branch group with a device communicator to get pynccl/custom-AR | 0.98 MB; all-reduce `(R+2N)*2 = 384` B/token in an `S`-rank group, 1-2 per block, none at `S=1` | `_ssm_transform`; Falcon norms stay after the reduce (`mamba_mixer.py:243-249`)
DP-6 | `dt_proj.weight` `[I/S, R]` channel-sharded, SSM only | `mamba_mixer.py:141-149` | `divide(I,S)` | — | 0.82 MB | channel alignment with conv/A/D
DP-7 | `dt_proj.bias` `[I/S]` sharded, kept out of the GEMM and passed to the kernels as fp32 `delta_bias` | `mamba_mixer.py:144-145, 527-530, 418, 474` | — | — | 5 KB | kernel call sites only
DP-8 | `A = -exp(A_log)` `[I/S, N]` fp32 channel shard, SSM only; shard taken from `conv1d.tp_rank` | `mamba_mixer.py:151-167, 171`; rename `models/mamba.py:202` | `narrow(0, tp_rank*width, width)`, equal shards assumed | — | 164 KB | per-rank offsets for uneven shards (4.4)
DP-9 | `D` `[I/S]` channel shard in the default (model) dtype, SSM only | `mamba_mixer.py:168-170, 416, 473`; `base_loader.py:53` | same loader as `A` | — | 5 KB | as DP-8
DP-10 | `out_proj.weight` is input-sharded **within** a role and **replicated across** roles: SSM `s` holds columns `[s*I/S,(s+1)*I/S)`, gate `g` columns `[g*I/M,(g+1)*I/M)`; partials reduced in the role's branch group | `mamba_sg.py:81-94` (`make_out_proj`), `136-137`; `mamba_mixer.py:182-184`; `mamba_mixer_gate.py:40-42`; loaders `linear.py:1700-1703`, `parameter.py:220-224` | `divide(I, role)` (`linear.py:1638`); `reduce_results=False` + `skip_bias_add=True` (`linear.py:1672-1676`) | SSM-only `out_proj` + broadcast (July); fully replicated `out_proj` (Nov-1); TP-wide reduce of zero-padded partials | 13.1 MB on **both** roles (stock TP-4: 6.6 MB; 26.2 MB at 1+1 vs 13.1 MB TP-2); all-reduce `H*2 = 5,120` B/token in an `S`/`M`-rank group (none at 1+1; fp32 doubles it on the uneven path) | `project`, load filters, memory per rank, replica identity (3.2)
DP-11 | `out_proj.bias` `[H]` full copy on every rank of both roles, added once per rank after the role reduce | `linear.py:1678-1686, 1700, 1737`; `mamba_sg.py:134, 136, 138-139` | bias has no `input_dim` -> never narrowed | — | 5 KB | —
DP-12 | `dt/b/c` RMSNorms: weightless for Falcon-Mamba and applied after the SSM-group reduce on every SSM rank; Jamba's weighted norms replicated on SSM ranks only (agent A) | `models/mamba.py:73-74`; `mamba_mixer.py:186-214, 243-249`; `layernorm.py:51-72` | input must be the fully reduced `[T, R]`/`[T, N]` (DP-5) | — | 0 B (Falcon) | none
DP-13 | conv state `[I/S, K-1]` (or SD-oriented) per block per layer on SSM ranks only; width from `conv1d.tp_size`; gate mixer has no spec | `mamba_mixer.py:515-521`; `mamba_utils.py:146-159`; `abstract.py:45-61`; `models/mamba.py:269-282` (`tensor_parallel_ssm_size or tensor_parallel_size`) | `divide(I,S)` (`mamba_utils.py:154`) | dummy spec on gate ranks (our 558de61) | 15 KB per sequence-block per layer (TP-4 7.7 KB); gate 0 | `kv_cache_utils`, page-size planning (agent 3)
DP-14 | temporal state `[I/S, N]` per block per layer on SSM ranks; dtype model dtype unless `mamba_ssm_cache_dtype` | `mamba_mixer.py:506-513`; `mamba_utils.py:84-96, 157` | `divide(I,S)` | — | 82 KB (TP-4 41 KB; 164 KB at 1+1) | as DP-13
DP-15 | the join `y*silu(z)` is formed on **both** roles for their own shard after one TP-wide `all_to_all_single` of channel-major `[I/role, T_pad]` slices (gate sends `silu(z)`, SSM sends ungated `y`); kernels run with `z=None` | `mamba_sg.py:103-123`; `mamba_mixer.py:319, 417, 475`; `mamba_mixer_gate.py:55-58`; `ops/mamba_ssm.py:226, 453-454, 712, 844-847` | equal tiling of `[0,I)` by both roles; identical row order and `T_pad` on all ranks; symmetric `split_sizes` | all-gather of `[y|g]` + replicated `out_proj` (Nov-1); P2P + broadcast (July); zero-padded all-reduce (Nov-22) | `(I/role)*2` B/token sent and received per rank over the TP group (5,120 at 2+2; 10,240 at 1+1; 2,560 at 4+4); 2 layout copies + `recv` + product per rank per layer | `project`; role geometry (`mamba_sg.py:58-75`); rotation bookkeeping (L64-75, 105-111, 121-122)
DP-16 | roles are positional, gate first, shifted by `rotation = mixer_index` under `--sg-rotate-roles`; every per-layer linear and the state take `tp_size/tp_rank` from the role | `mamba_sg.py:28-55`; `parallel_state.py:2103-2120`; `models/mamba.py:71-98, 140-152` | `gate_size + ssm_size == TP` (agent 1) | SSM-first; other schedules | `TP` branch communicators when rotating; weight/state per rank vary by layer | every DP above, per layer
DP-17 | padding: SSM `y` is zero-padded along tokens to `output.shape[0]` before the exchange; the gate side ships all `T_pad` rows; `output.copy_` writes `bias` into padding rows | `mamba_sg.py:103-104, 140`; `mamba_mixer_gate.py:57`; `mamba_mixer.py:341, 495, 550` | `T_pad` from the runner (`gpu_model_runner.py:3911-3926`), identical on all ranks | exchange only `T_a` rows (gate rank would need `T_a`, which it does not read) | bytes ∝ `T_pad` | runner padding (agent 3)

---

## 7. Open questions

1. Uneven splits in bf16 take the `torch.mm(..., out_dtype=fp32)` path that reads `out_proj.weight` directly (`mamba_sg.py:127-134`). Is a quantized `out_proj` in scope at all? If yes the path must go through `quant_method.apply` with an fp32 epilogue; if no, uneven + quantized should be rejected at config time.
2. At 4+4 (or any role size >= 3) in bf16, do the gate-side and SSM-side `output` replicas stay bitwise equal in practice? The 3.2 argument covers only 1+1 and 2+2. A one-line check (all-gather `output` across the TP group after layer 1 and after layer 64 and compare) would settle it; no test does it.
3. Was the choice to replicate `out_proj` across roles (DP-10) measured against the July broadcast? It costs `H*I/role*2` B of extra weight reads per gate rank per layer (13.1 MB at 2+2 on Mamba-2.8B) to save one broadcast of `[T_pad, H]`.
4. `project` performs two `[w, T_pad]` transpose-copies per rank per layer (L107-111 and L123) plus `recv` and `gated` allocations. Were these costed? The gate side could produce `silu(z)` channel-major directly (one transposed GEMM) and the SSM side already has channel-major `y` after prefill; the decode-only case forces a copy because `scan_outputs_d` is token-major.
5. The gate rank ships `T_pad` rows while the SSM rank zero-pads `T_a` rows. Under piecewise CUDA graphs with large capture sizes this moves `T_pad - T_a` garbage rows per layer; is it intended that the gate rank never learns `T_a` (it reads no metadata)?
6. The all-to-all is issued over the full TP group even when each rank has exactly one peer (even splits). Was a dedicated 2-rank pair group (or `ncclSend/Recv` via `GroupCoordinator`) considered, which would avoid synchronising all `TP` ranks per layer?
7. `load_weights` drops `conv1d/x_proj/dt_proj/A_log/D` for gate layers without any check that the dropped names exist on the SSM ranks for the same layer. Should the loader at least count them so a mis-sliced or renamed checkpoint fails loudly?
8. `D` is created with `torch.ones(local_width)` in the default dtype and `copy_`-loaded, so it is stored in bf16 for bf16 models while `A` and `dt_bias` are fp32 and prefill upcasts `D` (`self.D.float()`) but decode passes it as bf16. This is stock behaviour, not an SG change, but it is one of the few places where prefill and decode numerics differ per channel shard; worth knowing when comparing against TP at the 1e-6 level.
9. For (b) uneven shards, the `BasevLLMParameter` loaders only know `tp_rank/tp_size` (`parameter.py:65-66, 148-154, 220-224`). Is extending them with per-rank partition offsets acceptable upstream-wise, or should uneven shards be implemented as padded shards (a) with dead channels, which touches fewer stock files?
