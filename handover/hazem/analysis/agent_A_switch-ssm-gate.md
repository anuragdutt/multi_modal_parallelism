# Review of `hazem/switch-ssm-gate` (SSM/gate split for Mamba-1, Nov/Dec 2026 design)

Clone: `/tmp/pace-vllm-fork`, remote `hazem` = github.com/hazemmasarani/vllm. Base of all branches: `hazem/main` = upstream `3034c8d` ("[CI][PD] Add optional/nightly DSv4 Disaggregated eval (#42310)").
Branch lineage read: `hazem/ssm-gate-split-2` = commit `b84a237` ("Support split gate and SSM parallelism for Mamba and Jamba", Anurag Dutt, 2026-11-30, "Assisted-by: OpenAI Codex") and `hazem/switch-ssm-gate` = `b84a237` + `55ce7fb` ("Rotate Mamba gate and SSM roles across tensor-parallel ranks", 2026-12-01, same author/trailer). Both commit bodies contain only the trailers; there is no design text in git.
Citation convention: `switch-ssm-gate:<path>:L<n>` = line numbers of the file as it exists at `hazem/switch-ssm-gate` (read with `git show hazem/switch-ssm-gate:<path>`). Statements marked **(inference)** are my reading of intent or of behaviour I could not execute; everything else is what the code says.

---

## Executive summary

1. The split is a **new design, not the July one**: the exchange is a single `torch.distributed.all_to_all_single` over the whole TP group that moves `silu(z)` from gate ranks to SSM ranks and the ungated scan output `y` from SSM ranks to gate ranks in the same call (`switch-ssm-gate:vllm/model_executor/layers/mamba/mamba_sg.py:L113-L119`). No P2P send, no broadcast back.
2. **Both roles then compute the join and the output projection**: each rank forms `gated = send * recv` for its own channel shard (`mamba_sg.py:L120`), runs its `out_proj` shard, and all-reduces inside its *own role group* (`L137`). Gate ranks therefore hold an `out_proj` shard too; the block output is replicated on all ranks by construction, not by a broadcast.
3. **The gate multiplication moved out of the scan kernels**: SSM ranks call `selective_scan_fn(..., gate_p=None, ...)` and `selective_state_update(..., z=None)` (`switch-ssm-gate:vllm/model_executor/layers/mamba/mamba_mixer.py:L319, L417, L475`); the gate rank applies SiLU itself (`mamba_mixer_gate.py:L55`).
4. **Communication per block**: SSM rank = 1-2 branch-group all-reduces of `x_proj` output (`[T_sub, dt_rank+2N]`, one per prefill/decode sub-batch) + 1 TP-wide all-to-all (`[I/S, T_pad]` each way) + 1 branch-group all-reduce of `out_proj` partials (`[T_pad, H]`); gate rank = 1 all-to-all + 1 branch-group all-reduce. In the 1+1 (TP=2) configuration that the Mamba e2e test uses, that is **exactly one collective per block per rank**. Stock TP-4 is 2-3 four-rank all-reduces.
5. **Flags**: `--enable-sg-parallel`, `--tensor-parallel-ssm-size N`, `--tensor-parallel-gate-size M` (both required, `N+M == tp`, each `>= 1`), `--sg-rotate-roles` (`switch-ssm-gate:vllm/config/parallel.py:L124-L130, L449-L470`). Any split sizes are allowed as long as `intermediate_size` is divisible by both (`vllm/config/model.py:L1245-L1249`), so for I=5120/8192 only power-of-two role sizes exist (TP=4 admits only 2+2; 1+3 and 3+1 are rejected).
6. **Roles are positional, gate ranks first** (`[0, M)` gate, `[M, TP)` SSM) without rotation; with `--sg-rotate-roles` the gate window is shifted by one rank **per Mamba mixer** (`rotation = mixer_index`, `mamba_sg.py:L35, L44`), so every rank is SSM for `N/TP` of the layers and gate for `M/TP` of them. Weights and the recurrent state follow the per-layer role; one extra NCCL "branch" communicator is built per rotation (`vllm/distributed/parallel_state.py:L1829-L1850`).
7. **Only one new process-group family**: `mamba_branch` (per rotation, containing both the gate list and the SSM list, built with `use_device_communicator=False`, only when `tp > 2`). The exchange itself uses the stock TP `device_group`. All collectives in the new code are plain `torch.distributed` calls, not vLLM's pynccl/custom-allreduce paths.
8. **Weights reuse vLLM's linear layers**: `linear.py` gains `tp_size`/`tp_rank` override kwargs on `LinearBase`, `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `MinimaxM3QKVParallelLinearWithIndexer`, `RowParallelLinear`; the Mamba layers pass the role size/rank so the stock loaders slice by role. `MambaSGInputProjection` narrows the packed `[2I, H]` `in_proj` to the x- or z-half before the stock column sharding (`mamba_sg.py:L143-L166`).
9. **Mixer classes**: stock `MambaMixer` is SG-aware via an `sg_exchange` kwarg; `MambaMixerSSM` is a 5-line subclass that only forces that kwarg; `MambaMixerGate` is a new `PluggableLayer` that is **not** a `MambaBase` (no cache spec), holds `in_proj` (z-half shard) + `out_proj` shard, and dispatches through the same `torch.ops.vllm.mamba_mixer` op.
10. **Cache/reorder (our 558de61 bug class)**: handled differently from our fix. Gate ranks stay spec-less; instead `kv_cache_utils.py` keeps **empty groups with preserved indices** on spec-less workers, shares the block count from workers that have specs, and the scheduler config unions layer names across workers; `gpu_model_runner.py` **unconditionally appends the Mamba1 reorder threshold (1)** under SG and forces the Mamba1 CUDA-graph support floor on all ranks. So gate ranks reorder identically to SSM ranks without allocating dummy state.
11. **`kernel_warmup.py`**: the FlashInfer mixed-batch warm-up forward is skipped on every rank under SG (and its group check becomes `any(...)`) because gate ranks could otherwise run a collective-bearing dummy forward that SSM ranks skip.
12. **Tests**: a CPU unit test of the peer/shard map under rotation for (8,2), (3,1), (3,2); two kv_cache_utils unit tests for a cacheless gate worker; two GPU e2e tests comparing full-vocabulary fp32 raw logits (RMS delta < 1e-4, identical greedy tokens) of SG fixed and SG rotated against stock TP on tiny random-init Mamba (TP=2, 1+1) and Jamba (TP=4, 2+2) models with chunked prefill and mixed batches, `enforce_eager=True`.
13. **Not covered by any GPU test**: uneven role sizes (the FP32 `out_proj` path at `mamba_sg.py:L127-L133`), CUDA graphs, prefix caching, bf16/fp16, real model sizes, role sizes >= 3 (where I see an **(inference)** risk of the replicated residual stream drifting between the two role groups because the two groups reduce in different communicators and no full-TP all-reduce re-synchronizes them).
14. **Perf shape (arithmetic, not measured)**: for Mamba-2.8B 2+2 bf16 each rank streams ~26-28 MB of mixer weights per layer vs ~20.7 MB for a TP-4 rank (gate ranks now carry an `out_proj` shard too), so the same structural objection as in NOTES F1 applies; the win, if any, must come from fewer/cheaper collectives, which this design does deliver (2-rank reduces + one all-to-all instead of 4-rank all-reduces).
15. **Validation fence**: `VllmConfig.__post_init__` rejects SG with LoRA, speculative decoding or the V2 model runner (`vllm/config/vllm.py:L934-L942`); `ModelConfig.verify_with_parallel_config` restricts it to native `MambaForCausalLM`/`FalconMambaForCausalLM`/`JambaForCausalLM`.

---

## 1. Flags and configuration

### 1.1 Fields and CLI arguments

| field | type / default | where | CLI |
|---|---|---|---|
| `ParallelConfig.enable_sg_parallel` | `bool = False` | `switch-ssm-gate:vllm/config/parallel.py:L124-L125` ("Run the Mamba-1 SSM and gate on separate tensor-parallel ranks.") | `--enable-sg-parallel` (`vllm/engine/arg_utils.py:L1018-L1020`) |
| `ParallelConfig.sg_rotate_roles` | `bool = False` | `parallel.py:L126-L127` ("Shift the gate ranks by one tensor-parallel rank per Mamba mixer.") | `--sg-rotate-roles` (`arg_utils.py:L1021-L1023`) |
| `ParallelConfig.tensor_parallel_ssm_size` | `int \| None = Field(default=None, ge=1)` | `parallel.py:L128-L129` | `--tensor-parallel-ssm-size` (`arg_utils.py:L1024-L1026`) |
| `ParallelConfig.tensor_parallel_gate_size` | `int \| None = Field(default=None, ge=1)` | `parallel.py:L130-L131` | `--tensor-parallel-gate-size` (`arg_utils.py:L1027-L1030`) |

`EngineArgs` mirrors the four fields (`arg_utils.py:L474-L477`) and forwards them into `ParallelConfig(...)` (`arg_utils.py:L2114-L2117`). Because they are `EngineArgs` fields they are also accepted as `LLM(...)` kwargs, which is how the tests pass them.

### 1.2 Validation (in order of execution)

1. `ParallelConfig._validate_parallel_config` (`parallel.py:L449-L470`):
   - `if self.sg_rotate_roles and not self.enable_sg_parallel: raise ValueError("--sg-rotate-roles requires --enable-sg-parallel.")` (L452-L453)
   - with SG on: both sizes required (L455-L459) and `ssm_size + gate_size != self.tensor_parallel_size` is an error (L460-L465);
   - with SG off: either size set is an error (L466-L470).
   No equal-size requirement, no even-TP requirement; `ge=1` comes from the pydantic `Field`.
2. `ModelConfig.verify_with_parallel_config` (`switch-ssm-gate:vllm/config/model.py:L1218-L1249`): architecture must be one of `"MambaForCausalLM"`, `"FalconMambaForCausalLM"`, `"JambaForCausalLM"` and `model_impl != "transformers"` (L1223-L1236); then
   ```python
   intermediate_size = (
       self.hf_config.mamba_expand * self.hf_config.hidden_size
       if architecture == "JambaForCausalLM"
       else self.hf_config.intermediate_size
   )
   ...
   if intermediate_size % gate_size or intermediate_size % ssm_size:
       raise ValueError("Mamba's intermediate size must be divisible by both "
                        "the SSM and gate tensor-parallel sizes.")
   ```
   (L1237-L1249). The stock head-count check follows (L1251-L1258); for pure Mamba `total_num_attention_heads` is `getattr(hf_text_config, "num_attention_heads", 0)` (`vllm/transformers_utils/model_arch_config_convertor.py:L39-L40`), i.e. 0, so TP=3 (1+2 / 2+1) is admissible for pure Mamba but not for Jamba (32 heads).
   Consequence for the real models: I = 5120 (Mamba-2.8B) or 8192 (Falcon-Mamba-7B, Jamba) means role sizes must divide a power of two (x5 for 5120): TP=2 -> 1+1 only; TP=4 -> 2+2 only; TP=8 -> 4+4 only (1+7, 2+6, 3+5 all rejected).
3. `VllmConfig.__post_init__` (`switch-ssm-gate:vllm/config/vllm.py:L934-L942`): `enable_sg_parallel` with `lora_config`, `speculative_config` or `use_v2_model_runner` raises `"Mamba SSM-gate parallelism requires the V1 model runner with LoRA and speculative decoding disabled."`

### 1.3 Propagation

CLI -> `EngineArgs` -> `ParallelConfig` -> `initialize_model_parallel(parallel_config)` builds the branch groups (`vllm/distributed/parallel_state.py:L1829-L1850`) -> layer construction reads the sizes back from the *current vLLM config* via `get_tensor_model_parallel_gate_size()` / `get_tensor_model_parallel_ssm_size()` (`parallel_state.py:L2081-L2101`, each raises `RuntimeError("Mamba SSM-gate parallelism requires --enable-sg-parallel.")` if SG is off) -> `MambaSGExchange.for_mixer(parallel_config, intermediate_size, mixer_index)` returns `None` when SG is off, otherwise an exchange with `rotation = mixer_index if parallel_config.sg_rotate_roles else 0` (`mamba_sg.py:L28-L36`). The runner reads `self.parallel_config.enable_sg_parallel` directly (`vllm/v1/worker/gpu_model_runner.py:L7037, L7099`), as does `kernel_warmup` (`vllm/model_executor/warmup/kernel_warmup.py:L139`). `MambaForCausalLM.__init__` logs `"Mamba SSM-gate mixer routing TP=%d, SSM=%s, gate=%s"` once (`vllm/model_executor/models/mamba.py:L213-L220`); Jamba logs nothing.

---

## 2. Process groups (`vllm/distributed/parallel_state.py`)

- New module global `_MAMBA_BRANCH_GROUPS: list[GroupCoordinator] = []` and accessor `get_mamba_branch_group(rotation: int = 0)` returning `_MAMBA_BRANCH_GROUPS[rotation % len(_MAMBA_BRANCH_GROUPS)]` (`switch-ssm-gate:vllm/distributed/parallel_state.py:L1373-L1378`).
- Built inside `initialize_model_parallel`, right after `_TP` (`L1829-L1850`), **only if `tensor_model_parallel_size > 2`**:
  ```python
  if parallel_config.enable_sg_parallel and tensor_model_parallel_size > 2:
      gate_size = parallel_config.tensor_parallel_gate_size
      ...
      rotations = tensor_model_parallel_size if parallel_config.sg_rotate_roles else 1
      assert not _MAMBA_BRANCH_GROUPS
      for rotation in range(rotations):
          # Sort physical members for the process group. Weight shards use
          # the logical order starting at the rotation instead.
          rotated = [ranks[rotation:] + ranks[:rotation] for ranks in group_ranks]
          branch_groups = [
              branch
              for ranks in rotated
              for branch in (sorted(ranks[:gate_size]), sorted(ranks[gate_size:]))
          ]
          _MAMBA_BRANCH_GROUPS.append(
              init_model_parallel_group(branch_groups, get_world_group().local_rank,
                                        backend, group_name="mamba_branch",
                                        use_device_communicator=False))
  ```
  `group_ranks` here is the stock list of TP groups (`L1815-L1819`), so with DP/PP every TP group gets its own gate/SSM lists. One `GroupCoordinator` per rotation holds both lists; the constructor calls `torch.distributed.new_group` for every list (NCCL device group + gloo cpu group) and the process keeps the one containing its rank, with `rank_in_group = ranks.index(self.rank)` in the **sorted physical** order (`L435-L452`). `use_device_communicator=False` means no pynccl / custom-allreduce object is attached (`L481-L492`); the code only ever uses `.device_group`.
- Sizes/membership: gate list = `gate_size` ranks, SSM list = `tp - gate_size` ranks. For TP=2 (necessarily 1+1) no branch group exists and none is needed (see `mamba_sg.py:L53-L55`, which asks for one only when the role size is > 1).
- Role helpers (`L2103-L2121`):
  ```python
  def get_tensor_model_parallel_gate_rank(rotation: int = 0) -> int:
      gate_size = get_tensor_model_parallel_gate_size()
      tp_rank = get_tensor_model_parallel_rank()
      offset = (tp_rank - rotation) % get_tensor_model_parallel_world_size()
      if offset >= gate_size:
          raise RuntimeError(f"Tensor-parallel rank {tp_rank} is outside the Mamba gate.")
      return offset
  ```
  and symmetrically `get_tensor_model_parallel_ssm_rank` returns `offset - gate_size` when `offset >= gate_size`.
- **How a rank learns its role** (per layer): `MambaSGExchange.__init__` computes `self.is_gate = (tp_group.rank_in_group - rotation) % tp_size < gate_size` (`mamba_sg.py:L44`), `self.tp_size = gate_size if self.is_gate else ssm_size` (L47), `self.tp_rank = gate_rank(rotation) or ssm_rank(rotation)` (L48-L52), `self.branch_group = get_mamba_branch_group(rotation).device_group if self.tp_size > 1 else None` (L53-L55), `self.exchange_group = tp_group.device_group` (L45). Without rotation: ranks `[0, M)` are gate, `[M, TP)` SSM (same convention as the July code; the opposite of our `sg_one_collective_design.md` section 4, which put SSM ranks first).
- Teardown: `destroy_model_parallel` destroys and clears the list (`L2129-L2133`).
- Per-layer aspect: nothing in `parallel_state.py` is per layer except that there are `TP` communicators when rotating; the layer picks `_MAMBA_BRANCH_GROUPS[mixer_index % TP]`.

---

## 3. Data flow of one Mamba block

Symbols: `H` hidden, `I` intermediate, `N` = `ssm_state_size`, `R` = `time_step_rank`, `K` = conv kernel, `M` gate ranks, `S` SSM ranks, `T` = padded token count of the step (`output.shape[0]`), `T_p`/`T_d` prefill/decode token counts, `T_a = T_p + T_d`. Channel-major means `[channels, tokens]`.

### 3.1 Construction / weights per role

SSM rank with logical SSM rank `s` (class `MambaMixerSSM` = `MambaMixer` with `sg_exchange`; `switch-ssm-gate:vllm/model_executor/layers/mamba/mamba_mixer.py:L92-L184`), all layers built with `tp_size=S, tp_rank=s`:

| parameter | layer | shape on rank | checkpoint slice |
|---|---|---|---|
| `in_proj` | `MambaSGInputProjection(H, I, is_gate=False, tp_size=S, tp_rank=s)` (L118-L126) | `[I/S, H]` (+bias `[I/S]`) | rows `[s*I/S, (s+1)*I/S)` of the **x-half** (first `I` rows) of the packed `[2I, H]` tensor: `_branch_weight` narrows to `offset = 0` (`mamba_sg.py:L152-L156`), then the stock column loader narrows by `self.tp_rank * shard_size` (`vllm/model_executor/layers/linear.py:L550-L551`) |
| `conv1d` | `ColumnParallelLinear(K, I, tp_size=S, tp_rank=s)` (L96-L103) | `[I/S, 1, K]` (+bias `[I/S]`) | channels `[s*I/S, (s+1)*I/S)` |
| `x_proj` | `RowParallelLinear(I, R+2N, reduce_results=False, tp_size=S, tp_rank=s)` (L129-L137) | `[R+2N, I/S]` | input columns of the same channel range (`linear.py:L1702-L1703`) |
| `dt_proj` | `ColumnParallelLinear(R, I, bias=True, skip_bias_add=True, tp_size=S, tp_rank=s)` (L141-L149) | `[I/S, R]` + bias `[I/S]` | same channel range |
| `A`, `D` | `nn.Parameter` with custom loaders using `self.conv1d.tp_rank * width` (L151-L171) | `[I/S, N]` fp32, `[I/S]` | same channel range; `A = -exp(A_log)` (L157-L158); `A_log -> A` rename by `hf_to_vllm_mapper` (`models/mamba.py:L202`) |
| `out_proj` | `sg_exchange.make_out_proj(H, bias, prefix)` = `RowParallelLinear(I, H, skip_bias_add=True, input_is_parallel=True, reduce_results=False, tp_size=S, tp_rank=s)` (`mamba_sg.py:L81-L94`) | `[H, I/S]` + full bias `[H]` | input columns of the same channel range |
| state | `get_state_shape` with `tp_world_size=self.conv1d.tp_size` (L515-L521) | conv `[I/S, K-1]`, ssm `[I/S, N]` per block | n/a |

Gate rank with logical gate rank `g` (`MambaMixerGate`, `switch-ssm-gate:vllm/model_executor/layers/mamba/mamba_mixer_gate.py:L19-L47`): `in_proj = MambaSGInputProjection(H, I, is_gate=True, tp_size=M, tp_rank=g)` -> `[I/M, H]`, rows `[I + g*I/M, I + (g+1)*I/M)` of the packed tensor (the **z-half**: `offset = self.output_size if self.is_gate else 0`, `mamba_sg.py:L154`); `out_proj = make_out_proj(...)` with `tp_size=M, tp_rank=g` -> `[H, I/M]` + bias. **No conv, x_proj, dt_proj, A, D, no state, no cache spec.**

Both roles therefore partition the *same* channel axis `[0, I)`: SSM shards of width `I/S`, gate shards of width `I/M`. The exchange pairs the channel ranges that overlap.

### 3.2 `MambaSGExchange.project` - the join (`mamba_sg.py:L96-L140`)

```python
def project(self, local, output, out_proj, num_tokens):
    if num_tokens < output.shape[0]:
        local = torch.nn.functional.pad(local, (0, output.shape[0] - num_tokens))   # pad tokens to T
    send = (local.roll(self.peer_order_shift, dims=0) if self.peer_order_shift else local.contiguous())
    recv = torch.empty_like(send)
    torch.distributed.all_to_all_single(recv, send,
        output_split_sizes=self.split_sizes, input_split_sizes=self.split_sizes,
        group=self.exchange_group)                                                 # whole TP group
    gated = send * recv
    if self.peer_order_shift:
        gated = gated.roll(-self.peer_order_shift, dims=0)
    gated = gated.transpose(0, 1).contiguous()                                     # [T, I/role]
    if self.uneven and gated.dtype in (torch.float16, torch.bfloat16):
        projected = torch.mm(gated, out_proj.weight.T, out_dtype=torch.float32)    # CUDA
        bias = out_proj.bias
    else:
        projected, bias = out_proj(gated)                                          # RowParallelLinear, no reduce
    self.reduce(projected)                                                         # all_reduce in branch group if role size > 1
    if bias is not None:
        projected.add_(bias)
    output.copy_(projected)
```

- `local` is channel-major `[I/role, T_a]`; `split_sizes` (computed once in `__init__`, `L62-L75`) is indexed by **physical TP rank** and is non-zero only for peers of the *other* role whose channel range overlaps this rank's range: `lo = max(start, peer_rank*peer_width); hi = min(end, (peer_rank+1)*peer_width); channels = max(0, hi-lo)`; the physical index of logical peer `p` is `(first_peer + p) % tp_size` with `first_peer = rotation + (gate_size if self.is_gate else 0)`. Rows destined to a peer that wrapped past `tp_size` must come first in the send buffer (all-to-all orders by physical rank), hence `peer_order_shift = wrapped_channels % width` and the `roll`.
- Because the overlap sent to peer `p` is exactly the overlap `p` sends back, `recv` row `c` is the peer's value for the same channel as `send` row `c`; `send * recv` is `silu(z_c) * y_c` on every rank that holds channel `c` (gate rank: `send = silu(z)`, `recv = y`; SSM rank: `send = y`, `recv = silu(z)`).
- `out_proj(gated)` returns the **partial** `[T, H]` for the rank's channels (no reduce: `reduce_results=False`, `linear.py:L1740-L1743`) plus the bias (skip_bias_add); `self.reduce` sums partials across the role group (`torch.distributed.all_reduce(value, group=self.branch_group)`, `mamba_sg.py:L77-L79`); the bias is added once after the reduce. Since the `S` SSM shards cover all `I` channels and so do the `M` gate shards, **each role group independently obtains the full `out_proj` output** -> `output` is identical on all ranks up to floating-point summation order.
- `uneven = gate_size != ssm_size` (L56): when shard boundaries differ between roles the two role groups sum the same channels in different groupings, so the author accumulates in fp32 (comment L125-L126) to keep the two replicas close. Even splits skip this (identical shard boundaries -> identical partials -> for 2-rank groups bitwise-identical sums).
- `output.copy_` overwrites the whole padded buffer (padded rows receive `0 @ W + bias`), unlike stock `output[:num_actual_tokens] = out` (`mamba_mixer.py:L504`).

### 3.3 SSM-rank forward (`MambaMixer.forward_impl`, `mamba_mixer.py:L266-L504`)

Prefill and decode share the same call; they are separated inside it as in stock vLLM (decode tokens first, then prefill tokens, `L343-L352, L540-L568`).

1. `projected_states = self.in_proj(hidden_states)[0].transpose(-2, -1)` -> `[I/S, T]`; under SG `hidden_states_BC, gate = projected_states, None` (L315-L319). No gate on this rank.
2. Profile run (`attn_metadata is None`, L325-L331): `self.sg_exchange.project(hidden_states_BC, output, self.out_proj, hidden_states.shape[0])` and return - the x-projection stands in for `y` so the collective sequence matches the gate rank's.
3. **Prefill** (`L384-L430`): `causal_conv1d_fn(hidden_states_BC_p, conv_weights, bias, activation, conv_states=conv_state, ...)` (L386-L401) -> `_ssm_transform(conv_out_p^T)` (L403-L405): `ssm_params = self.x_proj(x)[0]` **unreduced** (`reduce_results=False`), then `self.sg_exchange.reduce(ssm_params)` = all-reduce of `[T_p, R+2N]` across the `S` SSM ranks (L235-L237; a no-op when `S == 1`), split into `dt, B, C`, optional Falcon RMS norms, `dt_proj` without bias (L238-L257) -> `selective_scan_fn(conv_out_p, ssm_state, dt_p, self.A, B_p^T, C_p^T, self.D.float(), gate_p, time_proj_bias, delta_softplus=True, cache_indices=state_indices_tensor_p, has_initial_state=..., query_start_loc=..., block_size=mamba_block_size, ...)` (L409-L429) where the 8th positional argument `gate_p` is **`None`** -> the kernel returns the ungated `y_p` (`ops/mamba_ssm.py:L704-L712` signature `..., D=None, z=None, ...`; `L844 if z is None:` path).
4. **Decode** (`L432-L483`): `causal_conv1d_update(hidden_states_BC_d^T, conv_state, conv_weights, bias, activation, conv_state_indices=state_indices_tensor_d, ...)` (L447-L456) -> `_ssm_transform` again (second `x_proj` all-reduce of `[T_d, R+2N]`) -> `selective_state_update(ssm_state, conv_out_d^T, dt_d^T, self.A, B_d, C_d, self.D, time_proj_bias, z=gate_d.transpose(0, 1) if gate_d is not None else None, dt_softplus=True, state_batch_indices=..., dst_state_batch_indices=..., out=scan_outputs_d)` (L466-L480), `z=None` so the Triton kernel's `HAS_Z` branch (`ops/mamba_ssm.py:L226, L453-L454 out *= z * tl.sigmoid(z)`) is off.
5. Combine: `scan_outputs_combined = cat([decode, prefill], dim=-1)`; a new empty-batch branch `hidden_states_BC[:, :0]` keeps the rank in the collective when `T_a == 0` (L485-L490).
6. `self.sg_exchange.project(scan_outputs_combined, output, self.out_proj, num_actual_tokens)` and return (L492-L497).

So on the SSM rank the only differences from stock are: half the `in_proj`, `x_proj` reduced within the SSM group instead of the TP group, scan kernels without `z`, and `project` instead of `out_proj` + TP all-reduce.

### 3.4 Gate-rank forward (`mamba_mixer_gate.py:L54-L58`)

```python
def forward_impl(self, hidden_states, output):
    gate = torch.nn.functional.silu(self.in_proj(hidden_states)[0])     # [T, I/M]
    self.exchange.project(gate.transpose(0, 1), output, self.out_proj, gate.shape[0])
```
Identical for prefill and decode; the gate rank never looks at `attn_metadata`, state or the prefill/decode split - it relies on the token order of `hidden_states` being the same as on the SSM ranks (hence section 7). Between finishing the `in_proj` GEMM and the all-to-all the gate rank **blocks in the NCCL all-to-all** while SSM ranks run conv, `x_proj` (+reduce), `dt_proj` and the scan; it does nothing else. After the exchange it does the same product + `out_proj` shard + role all-reduce as the SSM ranks. Outside the mixer, gate ranks run everything else at full TP like any rank (embedding, norms, residual add in `MambaDecoderLayer.forward` (`models/mamba.py:L102-L116`), LM head; for Jamba also attention and MoE layers, section 6).

### 3.5 Rank-by-rank table for the e2e configurations

**(a) Mamba e2e test** (`tests/v1/e2e/general/test_mamba_sg_parallel.py:L97-L153`): `MambaConfig(hidden_size=96, intermediate_size=192, num_hidden_layers=2, use_bias=True)`, HF defaults (from memory, not re-verified locally) `state_size N=16`, `conv_kernel K=4`, `time_step_rank R=ceil(96/16)=6`; `dtype=float32`, TP=2, `gate=1, ssm=1`.

| | rank 0 (fixed: gate; rotated: gate for layer 0, SSM for layer 1) | rank 1 (fixed: SSM; rotated: SSM for layer 0, gate for layer 1) |
|---|---|---|
| weights (gate role) | `in_proj` z-half `[192, 96]`+bias, `out_proj` `[96, 192]`+bias | same when gate |
| weights (SSM role) | `in_proj` x-half `[192, 96]`+bias, `conv1d [192,1,4]`+bias, `x_proj [38, 192]`, `dt_proj [192, 6]`+bias, `A [192,16]`, `D [192]`, `out_proj [96, 192]`+bias, state conv `[192, 3]`, ssm `[192, 16]` | same when SSM |
| kernels (gate) | one GEMM + SiLU | |
| kernels (SSM) | `causal_conv1d_fn` / `_update`, `x_proj`, `dt_proj`, `selective_scan_fn` / `selective_state_update` (z=None) | |
| collectives per block | **1**: `all_to_all_single` on the TP group, `split_sizes = [0, 192]` on the gate rank / `[192, 0]` on the SSM rank, i.e. one `[192, T]` fp32 tensor each way; no branch groups (role size 1) | same |

**(b) Jamba e2e test** (`L158-L259`): `JambaConfig(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, attn_layer_offset=1, attn_layer_period=2, num_experts=4, num_experts_per_tok=2, mamba_d_state=8, mamba_dt_rank=8, mamba_proj_bias=True)`, `mamba_expand=2` -> `I = 256`, `mamba_d_conv=4` (HF defaults); layers 1 and 3 are attention, 0 and 2 are Mamba (mixer indices 0 and 1); TP=4, `gate=2, ssm=2`, so `I/M = I/S = 128` and gate logical `g` pairs exactly with SSM logical `s = g`.

| physical rank | fixed roles (both mixers) | rotated: mixer 0 (layer 0, rotation 0) | rotated: mixer 1 (layer 2, rotation 1) | `split_sizes` (fixed) |
|---|---|---|---|---|
| 0 | gate 0: `in_proj` rows `[256, 384)`, `out_proj` cols `[0,128)` | gate 0 | SSM 1: channels `[128, 256)`, state for layer 2 | `[0, 0, 128, 0]` |
| 1 | gate 1: rows `[384, 512)`, `out_proj` cols `[128, 256)` | gate 1 | gate 0 | `[0, 0, 0, 128]` |
| 2 | SSM 0: channels `[0, 128)` of x-half/conv/x_proj/dt_proj/A/D/out_proj + state | SSM 0 | gate 1 | `[128, 0, 0, 0]` |
| 3 | SSM 1: channels `[128, 256)` + state | SSM 1 | SSM 0: channels `[0, 128)`, state for layer 2 | `[0, 128, 0, 0]` |

This is exactly what the test asserts via `collective_rpc("ssm_layer_indices") == [[2], [], [0], [0, 2]]` (`L240-L246`): rank 0 owns Mamba state for layer 2 only, rank 1 for none, rank 2 for layer 0 only, rank 3 for both.

Collectives per block (2+2): SSM ranks: `x_proj` all-reduce `[T_p, 24]` and/or `[T_d, 24]` in the 2-rank SSM branch group (1 per present sub-batch), 1 TP-wide `all_to_all_single` carrying `[128, T]` to/from its partner, 1 all-reduce of `[T, 128]` partial `out_proj` in the SSM branch group -> 3-4 collectives; gate ranks: the all-to-all + 1 all-reduce `[T, 128]` in the gate branch group -> 2 collectives. All ranks also participate in the stock full-TP collectives of embedding, attention (`o_proj`), MoE and LM head.

Per step: multiply by the number of Mamba mixers (64 for Mamba-2.8B; for Jamba, the Mamba layers only).

### 3.6 Real-model byte arithmetic (Mamba-2.8B, I=5120, H=2560, N=16, R=160, bf16; arithmetic, not measured)

2+2: SSM rank per layer streams `in_proj` x-shard 2560x2560 (13.1 MB) + `out_proj` 2560x2560 (13.1 MB) + conv/x_proj/dt_proj/A/D (~2 MB) ~ 28 MB; gate rank 13.1 + 13.1 = 26.2 MB; stock TP-4 rank ~20.7 MB (NOTES F1). Exchange volume per layer: 2560 x T x 2 B each way (5 KB/token); `out_proj` reduce 5 KB/token in a 2-rank group; `x_proj` reduce 384 B/token in a 2-rank group. 1+1 (TP=2): each rank streams 26.2 MB (x-half 5120x2560) + 26.2 MB (`out_proj` full) ~ 54 MB vs TP-2's ~41 MB, with one 10 KB/token exchange per layer and no reduces.

---

## 4. `linear.py` changes (`switch-ssm-gate:vllm/model_executor/layers/linear.py`)

What was added: keyword-only `tp_size: int | None = None, tp_rank: int | None = None` overrides on

- `LinearBase.__init__` (`L259-L260`), resolved as `if tp_rank is None: tp_rank = get_tensor_model_parallel_rank() if not disable_tp else 0` / same for size, then `self.tp_rank = tp_rank; self.tp_size = tp_size` (`L283-L289`); `update_param_tp_status` copies them onto `BasevLLMParameter`s (`L291-L295`), which is what the v2 loaders (`param.load_column_parallel_weight`, `load_row_parallel_weight`, `L561-L567`, `L1713-L1720`) consult.
- `ColumnParallelLinear.__init__` (`L446-L457`): same resolution, `output_size_per_partition = divide(output_size, self.tp_size)`; the v1 loader shards with `start_idx = self.tp_rank * shard_size` (`L550-L551`).
- `MergedColumnParallelLinear.__init__` (`L638-L645`): the divisibility assert now uses the resolved `tp_size`.
- `QKVParallelLinear.__init__` (`L1010-L1022`) and `MinimaxM3QKVParallelLinearWithIndexer.__init__` (`L1418-L1436`): plumbing only (head division uses the override); **no SG user** - these exist so the kwargs are accepted uniformly through the class hierarchy.
- `RowParallelLinear.__init__` (`L1628-L1638`): `input_size_per_partition = divide(input_size, self.tp_size)`; the v1 loader narrows the input dim by `self.tp_rank * shard_size` (`L1702-L1703`). `forward` is unchanged: with `reduce_results=False` it returns the unreduced partial, with `skip_bias_add=True` it returns `(output, self.bias)` (`L1737-L1748`).
- Docstrings for `disable_tp` reworded to "If true, default to a single shard at rank zero." (several places).

Who uses it: `MambaMixer` (`conv1d`, `in_proj` via `MambaSGInputProjection`, `x_proj`, `dt_proj`: `mamba_mixer.py:L96-L149`), `MambaSGExchange.make_out_proj` (`mamba_sg.py:L84-L94`), `MambaMixerGate.in_proj` (`mamba_mixer_gate.py:L31-L39`). `MambaSGInputProjection(ColumnParallelLinear)` (`mamba_sg.py:L143-L166`) overrides both `weight_loader` and `weight_loader_v2` to first narrow a `[2I, ...]` checkpoint tensor (weight or bias) to the half selected by `is_gate` (`if loaded_weight.shape[0] == 2 * self.output_size: offset = self.output_size if self.is_gate else 0; return loaded_weight.narrow(0, offset, self.output_size)`), then defers to the stock column sharding. Note the stock `MergedColumnParallelLinear` path is still used when SG is off (`mamba_mixer.py:L110-L116`).

---

## 5. Mixer classes (`vllm/model_executor/layers/mamba/`)

| class | file | base | when instantiated | notes |
|---|---|---|---|---|
| `MambaMixer` | `mamba_mixer.py:L50-L530` | `MambaBase, PluggableLayer`, registered `"mamba_mixer"` | SG off (`sg_exchange=None`) | stock behaviour; the SG branches are the `if self.sg_exchange is not None` lines listed in section 3.3 |
| `MambaMixerSSM` | `mamba_mixer_ssm.py:L8-L12` | `MambaMixer` | SG on, rank is SSM for this layer | `def __init__(self, *, sg_exchange: MambaSGExchange, **kwargs): super().__init__(sg_exchange=sg_exchange, **kwargs)` - nothing else; it exists so the models/tests can tell roles apart by class |
| `MambaMixerGate` | `mamba_mixer_gate.py:L15-L58` | `PluggableLayer` only, registered `"mamba_mixer_gate"` | SG on, rank is gate for this layer | **not** `MambaBase`/`AttentionLayerBase` -> excluded from `get_layers_from_vllm_config(vllm_config, AttentionLayerBase)` so it contributes no KV-cache spec and no attention group; registers itself in `compilation_config.static_forward_context[prefix]` (`L44-L47`) under the **same prefix** as the SSM mixer on other ranks; `forward` calls the shared op `torch.ops.vllm.mamba_mixer(hidden_states, output, _encode_layer_name(self.prefix))` (`L49-L52`), whose implementation looks the layer up by name and calls `forward_impl` (`mamba_mixer.py:L571-L579`) - no second custom op |

`mamba_sg.py` provides to all of them: `MambaSGExchange` (role resolution, `tp_size/tp_rank` to hand to the linear layers, `reduce()` for the `x_proj` reduction, `make_out_proj()`, `project()` for the join), and `MambaSGInputProjection` (half-selecting loader).

---

## 6. Model wiring

### 6.1 `vllm/model_executor/models/mamba.py`

- `MambaDecoderLayer.__init__(..., *, sg_exchange: MambaSGExchange | None = None)` (`L54-L65`): `if sg_exchange is not None and sg_exchange.is_gate: self.mixer = MambaMixerGate(hidden_size, intermediate_size, use_bias, prefix=f"{prefix}.mixer", sg_exchange=...)` (L71-L78) else `mixer_cls = MambaMixer if sg_exchange is None else MambaMixerSSM` with the full stock argument list plus `sg_exchange` (L79-L98). Falcon-Mamba's `use_rms_norm`/`mixer_rms_eps` handling is unchanged (gate ranks never need those norms since they sit in `_ssm_transform`).
- `MambaModel.__init__` replaces the lambda with `get_layer(prefix)` that parses `layer_index = int(prefix.rsplit(".", 1)[1])` and passes `sg_exchange=MambaSGExchange.for_mixer(vllm_config.parallel_config, config.intermediate_size, layer_index)` (`L140-L152`, the `for_mixer` call at L149-L151). The rotation index is thus the **decoder-layer index** (every Mamba layer is a mixer).
- `MambaForCausalLM.get_mamba_state_shape_from_config` uses `tp_world_size=parallel_config.tensor_parallel_ssm_size or parallel_config.tensor_parallel_size` (`L269-L282`). Its only consumer is `vllm/platforms/interface.py:L853-L862`, which builds a `MambaSpec(..., block_size=-1).page_size_bytes` to derive the Mamba page size / block alignment for the hybrid cache manager, so the page-size the scheduler plans with matches the SSM rank's per-layer state (`I/S` channels).
- `load_weights` (`L298-L318`): builds `gate_layers = {f"backbone.layers.{index}" ... if isinstance(layer.mixer, MambaMixerGate)}` and wraps the weight iterator so that for those layers only names whose part after `.mixer.` starts with `in_proj.` or `out_proj.` are yielded; everything else (`conv1d`, `x_proj`, `dt_proj`, `A_log`, `D`) is dropped silently for gate layers. `AutoWeightsLoader` with the stock `hf_to_vllm_mapper` (`.A_log -> .A`, `L202`) does the rest.

### 6.2 `vllm/model_executor/models/jamba.py`

- `JambaMambaDecoderLayer.__init__(..., sg_exchange=None, **kwargs)` (`L121-L164`): same selection as Mamba with `intermediate_size = config.mamba_expand * config.hidden_size`, `use_rms_norm=True`, `rms_norm_eps=config.rms_norm_eps`.
- `JambaModel.__init__` (`L338-L373`): `mixer_indices = {layer_idx: mixer_idx ...}` enumerating only layers with `layers_block_type == "mamba"` (`L342-L349`); `get_layer` passes `MambaSGExchange.for_mixer(parallel_config, mamba_expand*hidden, mixer_idx)` for Mamba layers and `None` for attention layers (`L351-L373`). So for Jamba the rotation index is the **index among Mamba layers**, not the decoder-layer index.
- Attention (`JambaAttentionDecoderLayer`, `L204-`): untouched; `tp_size = get_tensor_model_parallel_world_size()` (L217), i.e. stock TP across **all** ranks including gate ranks. MoE (`JambaMoE` -> `FusedMoE(..., tp_size=tp_size, ...)`, `L92-L100`): untouched; no expert-parallel changes (the SG branch does not touch `enable_expert_parallel`). The Jamba e2e test's docstring says it checks "the split when gate ranks also run attention and routed experts" (`test_mamba_sg_parallel.py:L161`).
- `load_weights` (`L428-L455`): `gate_mixers = {f"layers.{idx}.mamba" ...}`; a name is skipped when it contains `.mamba.`, the prefix is a gate mixer and the suffix does not start with `in_proj.`/`out_proj.` (`L449-L455`). The stacked-param and expert mappings are stock.
- `JambaForCausalLM.get_mamba_state_shape_from_config` (`L598-L612`): `tp_world_size=parallel_config.tensor_parallel_ssm_size or parallel_config.tensor_parallel_size` (L607-L608).

---

## 7. State and cache

### 7.1 Allocation per role

Only `MambaMixer`/`MambaMixerSSM` instances are `MambaBase` and advertise a `MambaSpec` (`vllm/model_executor/layers/mamba/abstract.py:L45-L61`) with `shapes = get_state_shape()` = `(I/S, K-1)` conv and `(I/S, N)` ssm (`mamba_mixer.py:L515-L521`, `mamba_utils.py:L147-L159`). A worker's spec dict (`gpu_model_runner.py:L7662-L7699`) therefore contains exactly the Mamba layers for which that rank is SSM (plus attention layers for Jamba). Gate-only ranks of a pure Mamba model return `{}`.

### 7.2 `vllm/v1/core/kv_cache_utils.py` changes

- `get_kv_cache_config_from_groups` (`L1361-L1368`): the early return now triggers on `if not any(group.layer_names for group in kv_cache_groups)` instead of `len(kv_cache_groups) == 0`, and returns `KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups)` - i.e. the **projected (empty-layer) groups are kept** with their indices ("Keep group indices aligned with the scheduler on workers without cache layers"). The stock `_project_kv_cache_groups_to_worker` (`L2009-L2048`) already produces `KVCacheGroupSpec([], spec)` for a worker that owns no layer of a global group.
- `get_kv_cache_configs` (`L2051-L2206`): `memory_groups_per_worker = [groups if worker_spec else [] ...]` (`L2115-L2119`) is used for the `num_gpu_blocks_override` adjustment, `_auto_fit_max_model_len` and the memory sufficiency check (`L2130, L2144, L2147`) so spec-less workers are skipped there; `min_num_blocks` is the minimum over workers **with** specs, `default=1` (`L2170-L2179`), then assigned to every worker (`L2180-L2187`); the capacity log runs only `if worker_spec:` (`L2189`). Net effect: a gate worker gets `num_blocks` equal to the SSM workers', zero tensors, and one empty group per global group.
- `generate_scheduler_kv_cache_config` (`L1807-L1824`): picks the first worker config that has any layer names, deep-copies it, and sets each group's `layer_names` to the **ordered union across all workers** of that group index (`dict.fromkeys(name for worker_config in kv_cache_configs for name in worker_config.kv_cache_groups[group_index].layer_names)`). This is what makes rotation work: with rotation different SSM workers own different Mamba layers, and the scheduler must know all of them.

### 7.3 `vllm/v1/worker/gpu_model_runner.py` changes

- `calculate_reorder_batch_threshold` (`L7086-L7109`): after collecting thresholds from the attention groups, `if self.parallel_config.enable_sg_parallel: reorder_batch_thresholds.append(Mamba1AttentionMetadataBuilder.reorder_batch_threshold)` (`L7099-L7103`, class attribute `= 1` from `BaseMambaAttentionMetadataBuilder`, `vllm/v1/attention/backends/mamba_attn.py:L81`). Comment: "Gate ranks also need to put decode tokens first for the exchange."
- `_check_and_update_cudagraph_mode` (`L7022-L7068`): `if self.parallel_config.enable_sg_parallel: min_cg_support = AttentionCGSupport.UNIFORM_BATCH; min_cg_attn_backend = Mamba1AttentionBackend.__name__` (`L7037-L7040`) before scanning the real backends. `resolve_cudagraph_mode_and_sizes` then downgrades a requested `FULL` mixed-batch mode to `FULL_AND_PIECEWISE`/`FULL_DECODE_ONLY` on every rank (`vllm/config/compilation.py:L1338-L1362`), so gate ranks (which, lacking a Mamba group, would otherwise see `ALWAYS`) pick the same mode and padding as SSM ranks. Comment: "Mamba's capture constraints apply even on ranks without its state."

### 7.4 Do gate ranks own Mamba cache groups / reorder identically? (our 558de61 bug)

- Gate ranks **do not own a Mamba spec** and allocate no state. They **do** own a `KVCacheGroupSpec([], mamba_spec)` entry in `kv_cache_config.kv_cache_groups` with the same index as the SSM ranks' Mamba group, so `_may_reorder_batch`'s `if len(self.kv_cache_config.kv_cache_groups) == 0: return` (`L1119-L1120`) no longer short-circuits, and `may_reinitialize_input_batch` gets a block-table slot for that group because `prepare_kernel_block_sizes` appends `kv_cache_spec.block_size` for any `MambaSpec` group irrespective of attention groups (`vllm/v1/worker/utils.py:L385-L387`). No attention group / metadata builder is created for the empty group (`initialize_attn_backend` iterates `kv_cache_group_spec.layer_names`, `L6922`), so the threshold comes from the explicit append in 7.3.
- Result: every rank applies `reorder_batch_to_split_decodes_and_prefills(..., decode_threshold=1)` (`vllm/v1/attention/backends/utils.py:L663-L691`) on the same `SchedulerOutput`, so row orders match. This is the same end state as our `558de61` reached by a different route: we made `MambaMixerGate` a `MambaBase` advertising the paired SSM spec under the same layer name (gate ranks allocate an unused state buffer); this lineage keeps gate ranks spec-less and instead teaches the cache-config pipeline and the runner to tolerate empty groups. Verified by the unit tests in section 10.2, and by the e2e tests' mixed admission (3-token prompt decoding while a 48-token prompt is chunk-prefilled with `max_num_batched_tokens=32`).

---

## 8. The rotation commit `55ce7fb` (`git diff hazem/ssm-gate-split-2..hazem/switch-ssm-gate`)

What rotates: the **role assignment per Mamba mixer**. In `b84a237` the role was fixed per rank for the whole model (`mixer_cls = MambaMixerGate if tp_rank < gate_size else MambaMixerSSM` in both models; `MambaSGExchange(intermediate_size, is_gate=...)` with `split_sizes[index]` where `index = gate_size + peer_rank if is_gate else peer_rank`). In `55ce7fb`:

- `ParallelConfig.sg_rotate_roles` + CLI + validation ("`--sg-rotate-roles requires --enable-sg-parallel`").
- `MambaSGExchange.for_mixer(parallel_config, intermediate_size, mixer_index)` with `rotation = mixer_index if sg_rotate_roles else 0`; `__init__` derives `is_gate`, `tp_rank`, `branch_group` from `rotation` (section 2). The models stopped choosing the class themselves and now ask `sg_exchange.is_gate` per layer (`models/mamba.py:L71`, `models/jamba.py:L138`).
- `parallel_state.py`: `_MAMBA_BRANCH -> _MAMBA_BRANCH_GROUPS` (one communicator per rotation, members sorted), `get_mamba_branch_group(rotation)`, `rotation` parameter on the two role-rank helpers.
- `mamba_sg.py`: physical-peer bookkeeping `first_peer`, `wrapped_channels`, `peer_order_shift`, and the `roll` before/after the all-to-all (`L62-L75, L105-L111, L121-L122`).
- `mamba_mixer_gate.py` / `mamba_mixer_ssm.py`: take `sg_exchange` instead of constructing one.
- Tests: the CPU shard-alignment test, the `MambaCacheLayout` worker extension and the `rotated = generate(**split_config, sg_rotate_roles=True)` arms with three-way comparisons.

How weights follow: each layer's linears are built with that layer's `tp_size/tp_rank`, so the loaders slice the checkpoint for the role the rank plays in that layer; `load_weights` skips SSM-only params exactly for the layers where the rank is gate (`isinstance(layer.mixer, MambaMixerGate)` is evaluated per layer). How the cache follows: each layer's `MambaMixerSSM` registers its spec on the rank that owns it; the scheduler config unions layer names (7.2). The e2e assertion `[[2], [], [0], [0, 2]]` shows the resulting placement for 2 mixers at TP=4.

Apparent purpose **(inference**, supported by the field docstring and by the CPU test's `assert ssm_counts == [tp_size - gate_size] * tp_size` and `"GSSSSSSG"` check at `L67-L69`): spread the SSM-side weight memory, state memory and compute over all ranks across depth, so no rank is permanently the lightly loaded gate rank. It does **not** change the per-layer critical path: within each layer the gate ranks still idle while the SSM ranks scan. Cost: `TP` extra NCCL communicators per rank and the roll copies when `peer_order_shift != 0` (only for uneven splits where some but not all peers wrap).

---

## 9. `kernel_warmup.py` change (`switch-ssm-gate:vllm/model_executor/warmup/kernel_warmup.py:L134-L159`)

Stock condition for the FlashInfer mixed-batch warm-up `_dummy_run(num_tokens=16, ..., force_attention=True, create_mixed_batch=True)` was `not is_pooling_model and worker.model_runner.attn_groups and all(_is_flashinfer_backend(group.backend) for groups in attn_groups for group in groups)`. The branch inserts `and not worker.vllm_config.parallel_config.enable_sg_parallel` and replaces the truthiness test with `any(worker.model_runner.attn_groups)`. Why (from the comment at L136-L138 and the structure): under SG a Jamba gate rank's groups are `[attention(FlashInfer), empty Mamba]` -> `all(...)` true -> it would run this extra forward, while SSM ranks (`[attention, Mamba]`) would not -> a collective-count mismatch (hang). For a pure-Mamba gate rank `attn_groups == [[]]` is truthy and `all()` over an empty iterator is `True`, so without the `any()` fix the gate rank alone would also run it. The branch simply disables the warm-up for all ranks when SG is on.

---

## 10. Tests

### 10.1 `tests/v1/e2e/general/test_mamba_sg_parallel.py` (259 lines, new)

- `test_mamba_sg_rotation_keeps_shards_aligned` (`L21-L69`, CPU, parametrized `(tp_size, gate_size) in [(8, 2), (3, 1), (3, 2)]`): monkeypatches `config.get_current_vllm_config`, `parallel_state._TP` (a `SimpleNamespace(world_size, rank_in_group, device_group=None)`) and `_MAMBA_BRANCH_GROUPS`, builds `MambaSGExchange.for_mixer(parallel_config, 12, layer)` for every rank and every rotation `layer in range(tp_size)`, and checks that after `channels.roll(peer_order_shift)` and `split(split_sizes)` each chunk goes to a peer of the other role and equals exactly the channel overlap `range(lo, hi)`; that every rank is SSM in `tp_size - gate_size` of the `tp_size` rotations; and that rotation 7 at TP=8 yields roles `"GSSSSSSG"`. These are all **uneven** splits (2+6, 1+2, 2+1).
- `assert_matching_logits(baseline, split, vocab_size)` (`L81-L92`): for each request, `reference.token_ids == result.token_ids` and, per generated position, RMS over the full vocabulary of `actual.logprob - expected.logprob` `< 1e-4` (the runs use `logprobs_mode="raw_logits"` and `logprobs=-1`, so these are raw logits for all tokens).
- `test_mamba_ssm_gate_logits_match_tensor_parallel` (`L95-L153`, `@multi_gpu_test(num_gpus=2)`): random-init `MambaForCausalLM(MambaConfig(vocab_size=128, hidden_size=96, intermediate_size=192, num_hidden_layers=2, use_bias=True))` saved to `tmp_path` with `torch.manual_seed(0)`; prompts `[1, 23, 41]` and `[1, 37] * 24` (48 tokens); `SamplingParams(temperature=0.0, logprobs=-1, max_tokens=4, ignore_eos=True, detokenize=False)`; engine kwargs `skip_tokenizer_init=True, logprobs_mode="raw_logits", max_logprobs=-1, dtype="float32", tensor_parallel_size=2, distributed_executor_backend="mp", enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=True, max_model_len=64, max_num_batched_tokens=32, max_num_seqs=2, gpu_memory_utilization=0.2`. Three runs: `baseline = generate()`, `fixed = generate(enable_sg_parallel=True, tensor_parallel_gate_size=1, tensor_parallel_ssm_size=1)`, `rotated = generate(..., sg_rotate_roles=True)`; asserts baseline~fixed, baseline~rotated, fixed~rotated. The 32-token budget forces the 48-token prompt to prefill in two chunks while the short prompt already decodes: mixed batches plus a decode-first reorder on every rank.
- `test_jamba_ssm_gate_logits_match_tensor_parallel` (`L156-L259`, `@multi_gpu_test(num_gpus=4)`): the Jamba config from section 3.5(b); writes a FusedMoE tuned-config JSON for `(num_experts=4, intermediate_size//4, "float32")` into `tmp_path` and sets `VLLM_TUNED_CONFIG_FOLDER` (comment: "The default MoE tile can exceed Ampere shared memory in FP32."); same engine kwargs with `tensor_parallel_size=4`, `async_scheduling=False`, `worker_extension_cls=f"{__name__}.MambaCacheLayout"` (an RPC-able method listing the decoder-layer indices whose spec is a `MambaSpec`, `L72-L78`); in the rotated arm asserts `collective_rpc("ssm_layer_indices") == [[2], [], [0], [0, 2]]`; then the same three-way logit comparison with `gate=2, ssm=2`.
- Launch: `multi_gpu_test` applies `create_new_process_for_each_test()` (fork on CUDA, `tests/utils.py:L1927-L1946, L2010-L2023`) and GPU-count marks; `vllm_runner` is the `VllmRunner` fixture wrapping `LLM(...)` (`tests/conftest.py:L901-L988`; note it injects `compilation_config={"cudagraph_capture_sizes": [4]}` unless given, irrelevant here because `enforce_eager=True`). Commands:
  `pytest tests/v1/e2e/general/test_mamba_sg_parallel.py -k rotation_keeps` (no GPU), `pytest tests/v1/e2e/general/test_mamba_sg_parallel.py::test_mamba_ssm_gate_logits_match_tensor_parallel` (2 GPUs), `...::test_jamba_ssm_gate_logits_match_tensor_parallel` (4 GPUs). Both GPU tests need `transformers` with `MambaConfig`/`JambaConfig` and write random checkpoints to `tmp_path` (no downloads).

### 10.2 `tests/v1/core/test_kv_cache_utils.py` changes (`L1861-L1925`)

- `test_get_kv_cache_configs_with_cacheless_mamba_gate(gate_rank in {0,1}, num_blocks_override in {None, 8})`: two workers, only the SSM worker has `{"backbone.layers.0.mixer": mamba_spec}` and `16 * page_size` of memory; expects the gate worker's config `KVCacheConfig(num_blocks=16 or 8, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec([], spec)])`, the SSM worker's config with one tensor `size=page_size*num_blocks, shared_by=[layer]`, and `generate_scheduler_kv_cache_config(configs) == configs[ssm_rank]`.
- `test_get_kv_cache_configs_attention_free`: now two spec-less workers -> both `KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])`, and the scheduler config equals that.
- `test_scheduler_cache_includes_hybrid_mamba_state_from_ssm_worker`: gate config `[attention_group, KVCacheGroupSpec([], mamba_spec)]`, SSM config `[attention_group, KVCacheGroupSpec(["mamba"], mamba_spec)]` -> scheduler groups equal the SSM's; the gate config's empty group is left untouched.

---

## 11. Differences from the July design (NOTES.md 3.2-3.3, F1) and from `origin/mmp/sg`

Our `origin/mmp/sg` (`385cfc7` = the July container code imported onto a v0.24.0-lineage tree, no merge base with `hazem/main`; `558de61` = gate mixer registered as a `MambaBase`; `72a5cad` docstring) is the July design, so one list serves both; item 7 notes where our fix differs.

1. **Flags / role sizes**: July `--enable-mamba-sg`, equal halves only (1+3 only in an uncommitted patch); now `--enable-sg-parallel --tensor-parallel-ssm-size N --tensor-parallel-gate-size M [--sg-rotate-roles]`, any `N+M = TP` with `I % N == I % M == 0`.
2. **Exchange topology**: July = pair group `send(z)` gate->SSM then `broadcast(output)` SSM->gate (plus two SSM-group all-reduces): four communication steps per block, gate ranks receive the finished output. Now = one `all_to_all_single` over the TP group exchanging `silu(z)` and `y` simultaneously; **no broadcast**; both roles finish the block themselves.
3. **Where the gate is applied**: July passed raw `z` into the scan kernels (`z=`), SiLU inside the kernel; now SiLU on the gate rank, kernels run with `z=None`, product after the exchange in `project`.
4. **`out_proj`**: July only on SSM ranks (input shard `I/k`, SSM-group reduce); now on both roles with role-size shards and role-group reduces - gate ranks hold `out_proj` weight, SSM ranks hold a smaller `out_proj` shard than before.
5. **Weight storage/loading**: July hand-rolled `nn.Linear`s and loaders (`MambaMixerSSM` 580 lines, `MambaMixerGate` 143 lines, custom op `mamba_mixer_ssm`/`mamba_mixer_gate`, `A_log->A` in a custom `load_weights`); now `MambaMixerSSM` is 12 lines, the stock `MambaMixer` is reused with `tp_size/tp_rank` overrides added to `linear.py`, one custom op, stock `hf_to_vllm_mapper`.
6. **Process groups**: July `mamba_sg_branch` + `mamba_sg_pair` with device communicators and a separate `mamba_sg_parallel_state.py`; now a single `mamba_branch` family (list, per rotation), `use_device_communicator=False`, exchange on the stock TP `device_group`, all via `torch.distributed`.
7. **Cache groups / reorder**: July gave gate ranks no groups (F2 corruption); our `558de61` made the gate a `MambaBase` with the paired spec and layer name (gate allocates an unused state buffer); this lineage keeps the gate spec-less and instead preserves empty groups, unions layer names for the scheduler, appends the Mamba1 reorder threshold under SG and pins the CUDA-graph support floor.
8. **Validation**: new architecture/impl checks, divisibility check, LoRA/spec-decode/V2-runner exclusion; July had an even-TP check only.
9. **Rotation of roles per layer**: new.
10. **Jamba**: July's second commit special-cased Jamba's gate spec; now Jamba uses the general mechanism, plus the `kernel_warmup` fix for FlashInfer hybrids.
11. **Tests**: July had none committed; now CPU + GPU tests with fp32 logit equality.
12. **Relative to our `sg_one_collective_design.md` (never built)**: that design was an all-gather of `[y | g]` with the x-side replicated on SSM ranks and `out_proj` replicated everywhere, SSM ranks first; this branch instead keeps the x-side sharded (one `x_proj` reduce per sub-batch inside the SSM group), shards `out_proj` per role, uses an all-to-all, and puts gate ranks first. It is one-collective only in the 1+1 case.

---

## 12. Correctness / performance risks visible in the code

1. **Uneven-split FP32 path is untested on GPU and bypasses the quant method**: `torch.mm(gated, out_proj.weight.T, out_dtype=torch.float32)` (`mamba_sg.py:L129`) reads `out_proj.weight` directly; with a quantized `out_proj` (non-dense weight layout) or any `quant_method` that transforms weights this is wrong, and it doubles the bytes of the `out_proj` all-reduce (fp32). Only even splits (1+1, 2+2) run on GPU in the tests. (`out_dtype=` on `torch.mm` is fine for the pinned `torch==2.11.0`.)
2. **(inference) Replicated residual stream can diverge between role groups**: in stock TP every rank receives bitwise-identical all-reduce results. Here gate ranks and SSM ranks compute `out` through different communicators (and, for uneven splits, different shard boundaries). For 2-rank role groups with even splits the partials are identical and `a+b` is commutative, so the e2e configs are safe; for role sizes >= 3 in bf16/fp16 the NCCL summation order inside the two communicators is not guaranteed equal, the mixer no longer contains any full-TP collective that would re-synchronize hidden states, and the vocab-parallel LM head would then gather logits computed from slightly different hidden states. The FP32 accumulation addresses only the shard-boundary case.
3. **CUDA graphs**: all new collectives are raw `torch.distributed` calls inside the opaque `mamba_mixer` custom op (`all_to_all_single` on the TP `device_group`, `all_reduce` on branch groups) rather than vLLM's graph-aware `GroupCoordinator` paths; the branch adjusts the mode resolution (7.3) but every test runs `enforce_eager=True`, so capture/replay with these collectives is unverified. `project` also allocates (`F.pad`, `roll`, `empty_like`, `transpose().contiguous()`) per layer per step, which would need to be capture-stable.
4. **Admissible configurations are narrow**: the divisibility rule leaves only 1+1 (TP=2), 2+2 (TP=4), 4+4 (TP=8) for I=5120/8192; the 3+1 / 1+3 arms of the earlier campaigns cannot be run on this branch.
5. **Weight bytes per rank grow**: gate ranks now stream an `out_proj` shard (`H x I/M`) in addition to the z-half; for 2+2 both roles read ~26-28 MB/layer vs ~20.7 MB for TP-4 (section 3.6), so decode at moderate batch is weight-bandwidth-worse per layer than TP-4 unless collective latency dominates. For 1+1 each rank reads ~54 MB/layer vs ~41 MB for TP-2.
6. **Gate ranks idle during the scan**: unchanged structural property; rotation balances memory, not the critical path.
7. **Branch all-reduces are torch NCCL, not custom-allreduce**: the many tiny `x_proj` reductions (`[T, R+2N]`) go through `torch.distributed.all_reduce` with no pynccl/custom-AR fast path (groups built with `use_device_communicator=False`).
8. **All-to-all over the whole TP group even when each rank has one peer**: in even splits the call carries zero-size splits to every non-peer; functionally fine, but it synchronizes all `TP` ranks per layer.
9. **Padded rows**: `output.copy_(projected)` writes `bias` into padding rows (harmless, but different from stock, which leaves them untouched).
10. **Scheduling features**: speculative decoding, LoRA and the V2 runner are refused outright (`vllm/config/vllm.py:L934-L942`). Prefix caching (`mamba_cache_mode == "all"`) is passed through unchanged on the SSM side and untested (`enable_prefix_caching=False` in both e2e tests). Chunked prefill is tested. Pipeline parallelism: rotation uses the global layer index and `_project_kv_cache_groups_to_worker` already handles PP; nothing SG-specific appears to break it **(inference, untested)**. DCP is irrelevant (`MambaBase.supports_dcp = False`).
11. **Silent weight skipping**: `load_weights` drops SSM-only parameters for gate layers without accounting for them in `loaded_params`; any strict "all weights loaded" check would see them as missing only if it compared against the checkpoint, which `AutoWeightsLoader` does not - so a mis-sliced checkpoint would not be noticed on gate ranks.
12. **`kernel_warmup`**: the FlashInfer mixed-batch warm-up is disabled for all ranks under SG, so Jamba on Hopper/Blackwell pays that JIT cost on the first real mixed batch.
13. **Scale of the tests**: 2-4 layer, H=96/128 random models in fp32 with 4 generated tokens; they prove the dataflow and the reorder/empty-group handling, not numerical behaviour at depth or in bf16.

---

## What it is for **(inference)**

Taken together with the field docstrings and test names: a Mamba-1-only alternative to TP that (a) halves the fan-in of every mixer collective (2-rank role groups instead of 4-rank TP groups) and replaces the two TP all-reduces by one all-to-all plus role-local reduces, with the 1+1 case reduced to a single collective per block; (b) lets the SSM-side work (conv, scan, state) run on fewer ranks with wider shards; (c) with `--sg-rotate-roles`, balances weight and state memory across ranks across depth so the configuration can be benchmarked without a permanently under-loaded gate rank. The author's e2e tests target exactly the two failure classes found earlier (mixed-batch reorder symmetry and scheduler/cache-config consistency across heterogeneous workers), which suggests this branch is the response to the F2 corruption finding.

---

## Open questions

1. Has the branch been benchmarked at all (none of the commits or tests carry numbers)? Which configuration runs in the author's container now: 2+2 fixed or rotated, with or without CUDA graphs?
2. Role sizes >= 3 and bf16: do the gate-side and SSM-side `out` replicas stay bitwise equal in practice (risk 2)? A one-line check (all-gather of `output` after a few layers) would settle it.
3. Why was `use_device_communicator=False` chosen for the branch groups (loses custom all-reduce for the tiny `x_proj` reductions)? Was the all-to-all measured against a 2-rank P2P pair exchange?
4. Does graph capture (`enforce_eager=False`, `FULL_AND_PIECEWISE`) work with `torch.distributed.all_to_all_single` inside the `mamba_mixer` op? The `_check_and_update_cudagraph_mode` change implies it was at least attempted.
5. With rotation at TP=4 and 64 layers each rank holds 32 layers of SSM state: is the Mamba page size / `num_blocks` planning (`platforms/interface.py:L858-L862` uses `I/S` per layer; `get_kv_cache_config_from_groups` general case sizes by the max number of layers in a group on that worker) consistent with the scheduler's assumption that every block table slot exists on every worker? The unit tests cover one layer only.
6. Is the quantized-`out_proj` case (uneven path) in scope, or should uneven splits be rejected unless the model is unquantized?
7. The divisibility rule forbids 1+3/3+1 for the real models; is a padded-shard variant planned, or are 1+1 / 2+2 / 4+4 the intended design space?
8. `load_weights` skips SSM parameters silently on gate ranks; should it at least verify that the skipped names correspond to parameters that exist on SSM ranks?
