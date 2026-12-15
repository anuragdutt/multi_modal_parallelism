# Pass 2, agent 5: tests, harness and readiness to run `hazem/switch-ssm-gate` in our environment

Scope: the committed tests on `hazem/switch-ssm-gate` (55ce7fb, base 3034c8d38), the Nov 22 branch's tests, the
Jamba harness and launch scripts copied to `handover/hazem/`, our `smoke_sg.py` / container / benchmark protocol, and
the dependency and build changes between our v0.24.0 base (ee0da84) and his base. Everything was read locally in the
read-only trees `/tmp/pace-vllm-hazem` (H), `/tmp/pace-vllm-base` (B) and `/tmp/pace-vllm-fork` (F); no machine was
contacted, nothing was edited. Builds on `agent_A_switch-ssm-gate.md` section 10, `agent_D_validation.md` and
`docs/hazem_handover.md` sections 5.D and 7; facts already established there are referenced, not repeated.
Statements beyond what a file literally says are marked "(inference)". Paths without a prefix are in H.

## Executive summary

1. **Committed test matrix.** One CPU test of the role/shard math (3 parametrizations: TP 8 gate 2, TP 3 gate 1,
   TP 3 gate 2), one 2-GPU test (random 2-layer Mamba-1, TP 2, 1+1 fixed and rotated vs stock TP 2), one 4-GPU test
   (random 4-layer Jamba, TP 4, 2+2 fixed and rotated vs stock TP 4, plus a per-rank state-ownership RPC), and three
   kv-cache unit tests (6 cases). Both GPU tests are **fp32, eager, prefix caching off, chunked prefill with 32-token
   chunks, `max_num_seqs` 2, 4 greedy tokens, full-vocabulary raw logits**, threshold: identical token ids and
   per-position RMSE < 1e-4. His JSON records 79 passed for the two files. Section 1.
2. **Fully offline and portable.** Both GPU tests write a seeded random checkpoint with `save_pretrained` to `tmp_path`;
   the Jamba test writes a tuned MoE config whose filename embeds the actual GPU name. No HF download, no
   `VLLM_ALLOW_INSECURE_SERIALIZATION` (the RPC goes through `worker_extension_cls`). With fewer GPUs visible the GPU
   tests are **skipped, not failed** (`tests/utils.py:1999-2006`). Each visible GPU must have about 20 percent free
   (`gpu_memory_utilization=0.2`). Commands in 1.4.
3. **The Jamba harness cannot run as copied.** `run.py:64` imports `fixed_continuation:FixedContinuation`, absent from
   the copies and the branch; `run.py:11,22` hard-code the model snapshot and tokenizer path (`--model` does not change
   the tokenizer); `compare.py:63` writes to `/mnt/data`. The missing module is a ~40-line `LogitsProcessor` that forces
   the next token from `extra_args["continuation"]`; vLLM's own `tests/v1/logits_processors/utils.py:53-99`
   (`DummyLogitsProcessor`) is a near drop-in template. Section 2.
4. **The `jamba_moe_compat` shim must not be carried over.** The compiled `topk_softmax` schema is identical in his base,
   his branch and our v0.24.0 fork (6 arguments, `csrc/libtorch_stable/moe/torch_bindings.cpp:8-11`) and matches the
   Python call (`vllm/_custom_ops.py:2298-2313`). The 7-argument `is_padding` extension the shim patches around came
   from his container's foreign `_moe_C.abi3.so`, not from building 3034c8d38. Section 2.4.
5. **Coverage map (section 3).** Covered: fp32 parity vs TP (fixtures and real Mamba-2.8B / Jamba-v0.1), chunked
   prefill with mixed batches, scheduler/cache consistency across heterogeneous workers, uneven roles in fp32 on
   Mamba-2.8B. Partly: bf16 (manual, no threshold), CUDA graphs (manual bf16 and fp32 fixtures only), prefix caching
   (manual, with an unexplained 5e-4 to 9e-4 fp32 TP-vs-split gap), concurrency above 4 (capacity probes only, outputs
   unchecked), rotation on real checkpoints (capacity only). Not covered: Falcon-Mamba, long generations (nothing beyond
   8 generated tokens except our bf16 smoke test on our own code), bf16 rotation, speculative decoding and LoRA
   (rejected by config, `vllm/config/vllm.py:934-943`), any split-vs-TP performance of the Dec code.
6. **Our image can build his base as-is.** Between ee0da84 and 3034c8d38: torch 2.11.0 / CUDA toolchain unchanged;
   new runtime pins (torchcodec, PyNvVideoCodec, nvtx, flashinfer 0.6.13, humming 0.1.10, tokenspeed-mla 0.1.8) are
   all optional and not imported on the Mamba/Jamba path; no new build dependency; one new pure-C++ extension
   (`fs_io_C`, guarded import); `_C_stable_libtorch` source list reshuffle; vllm-flash-attn `GIT_TAG` moved
   (re-download and recompile, network needed on the first build); CUTLASS v4.4.2 unchanged; `_qutlass_C` still not
   built for sm_86 (harmless warning). Expected rebuild 20-30 min (inference from the 19-min record). Section 4.
7. **`smoke_sg.py` needs two changes**: the flag (`enable_mamba_sg` -> `enable_sg_parallel=True,
   tensor_parallel_ssm_size=1, tensor_parallel_gate_size=1`, optional `sg_rotate_roles=True`) and the rank criterion.
   Under his design gate ranks keep an **empty-layer group at the same index** and get Mamba1's reorder threshold
   appended, so "0 groups or None threshold" is vacuous. The invariant the code establishes is: same group count and
   specs per index on every rank, same `num_blocks`, same non-None `reorder_batch_threshold`, and each Mamba layer owned
   by exactly `tensor_parallel_ssm_size` ranks (fixed: SSM ranks own all; rotated: rank r owns layer L iff
   `(r - L) % tp >= gate_size`, rotation = layer index for Mamba, mixer index for Jamba). Section 4.4.
8. **Server flags.** `--enable-sg-parallel --tensor-parallel-ssm-size N --tensor-parallel-gate-size M
   [--sg-rotate-roles]` (`vllm/engine/arg_utils.py:1018-1030`); his runs used mp executor, bf16, TP 4, 2+2,
   `max_model_len` 4096, chunked prefill 512, `max_num_seqs` 4, `async_scheduling=False` (Jamba only), prefix caching on
   (harness) or off (tests, Dec 6 server). Section 5.1.
9. **Protocol mapping (design doc section 8).** The 3+1 and 1+3 cells are **impossible** on both real models (5120 and
   8192 are not divisible by 3, `vllm/config/model.py:1222-1249`); feasible cells are TP-4 stock vs 2+2 fixed vs 2+2
   rotated (and TP-2 vs 1+1). "CUDA graphs on" under SG means FULL graphs for uniform decode batches only
   (`gpu_model_runner.py:7037-7040`), the same as stock Mamba1. `NCCL_P2P_LEVEL=SYS` is orthogonal (his exchange is raw
   `torch.distributed` on the TP device group). `--max-num-seqs 128` is far beyond anything he validated (4 resident).
10. **AIPerf 0.11.0 vs 0.14.** His scripts need `aiperf>=0.14,<0.15`: `--public-dataset speed_bench_throughput_1k`
    (SPEED-Bench restored as a public dataset in 0.14.0, downloaded from HF), comma-list `--concurrency 1,2,...,512`
    sweeps in one run, `--ui simple`, `--extra-inputs temperature:0 min_tokens:1`. Our 0.11.0 flags
    (`--custom-dataset-type speed_bench_throughput_1k --input-file <jsonl>`, `--osl`, `--request-count`,
    `--warmup-request-count`) still exist in the current CLI reference (verified on `main`, not on 0.14.0 exactly).
    Adopt `--ui simple`, model discovery from `/v1/models`, timestamped artifact dirs; keep `ignore_eos:true`,
    `--osl 128`, fixed request counts, two trials. Section 5.3.
11. **Nov 22 tests.** The config/CLI tests port with four renames and one semantic change (a zero role size is now
    rejected at the field level); the lifecycle test ports in spirit (`_MAMBA_BRANCH_GROUPS` cleared on destroy; no
    conflict check exists in Dec); the role-math test is superseded by the Dec CPU test; the signed-product emulation
    tests a removed function, but its monkeypatch-the-collective technique is the only CPU route to a value-level check
    of `MambaSGExchange.project()`, which Dec lacks. Section 6.
12. **Ranked blockers (section 7):** (1) prefix-caching parity gap vs the 1e-4 threshold, with the benchmark server's
    prefix-caching default unverified; (2) infeasible 3+1 / 1+3 cells; (3) harness irreproducible (missing module,
    hard-coded paths, missing producer scripts); (4) four free GPUs needed, old container's server must be stopped;
    (5) first build needs network and ~20-30 min, version label says 0.24.0; (6) `smoke_sg.py` rewrite; (7) graph
    mode pinned to uniform batches and kernel warmup skipped under SG; (8) coverage gaps above; (9) AIPerf version
    split between host (0.11.0) and his scripts (0.14).

---

## 1. Committed tests

### 1.1 Files

- `tests/v1/e2e/general/test_mamba_sg_parallel.py` (259 lines, new; added in b84a237, extended in 55ce7fb).
- `tests/v1/core/test_kv_cache_utils.py`: +70 lines at L1861-1925 (three new tests, one rewritten); the file has 62
  `test_` functions vs 60 in B.
- Nothing else under `tests/` changed (`git diff --stat 3034c8d38..HEAD`).

### 1.2 Matrix

| test | device | fixture (random init, seed 0) | dtype | TP / backend | roles | rotation | execution | prefix caching | chunked prefill | batching | prompts | sampling | tolerance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `test_mamba_sg_rotation_keeps_shards_aligned[(8,2),(3,1),(3,2)]` L21-69 | CPU, no engine | none; `intermediate_size=12`; monkeypatched `ParallelConfig`, `_TP`, `_MAMBA_BRANCH_GROUPS` | n/a | 8 and 3 (fake group) | 2+6, 1+2, 2+1 | on, all `tp` rotations | n/a | n/a | n/a | n/a | n/a | n/a | exact index equality |
| `test_mamba_ssm_gate_logits_match_tensor_parallel` L95-153 | 2 GPUs (`@multi_gpu_test(num_gpus=2)`) | `MambaConfig(vocab 128, hidden 96, intermediate 192, 2 layers, use_bias=True)`, rest transformers defaults | float32 | 2, `mp` | 1+1 | fixed and rotated arms | `enforce_eager=True` | off | on, `max_num_batched_tokens=32` | `max_num_seqs=2`, `max_model_len=64`, `gpu_memory_utilization=0.2` | `[1,23,41]` (3 tokens), `[1,37]*24` (48 tokens) | greedy, `max_tokens=4`, `ignore_eos`, `logprobs=-1`, `logprobs_mode="raw_logits"`, `max_logprobs=-1`, `detokenize=False`, `skip_tokenizer_init` | token ids equal; per position RMS over 128 logits < 1e-4; 3 pairwise comparisons (TP vs fixed, TP vs rotated, fixed vs rotated) |
| `test_jamba_ssm_gate_logits_match_tensor_parallel` L156-259 | 4 GPUs (`num_gpus=4`) | `JambaConfig(vocab 256, hidden 128, intermediate 256, 4 layers, 4 heads / 2 KV heads, attention at layers 1 and 3, 4 experts top-2 on every layer, d_state 8, dt_rank 8, proj bias, untied embeddings)`; d_inner = `mamba_expand * hidden` = 256 with the transformers default expand 2 (inference) | float32 | 4, `mp` | 2+2 | fixed and rotated arms | eager, `async_scheduling=False` | off | on, 32-token chunks | `max_num_seqs=2`, `max_model_len=64`, `gpu_memory_utilization=0.2` | same two prompts | same | same (256 logits); plus rotated arm asserts `collective_rpc("ssm_layer_indices") == [[2], [], [0], [0, 2]]` |
| `test_get_kv_cache_configs_with_cacheless_mamba_gate[gate_rank 0/1 x override None/8]` `test_kv_cache_utils.py:1861-1891` | CPU | one Mamba layer, 2 workers, only the SSM worker has the spec and `16 * page_size` memory | n/a | n/a | 1+1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | exact `KVCacheConfig` equality on both workers; scheduler config equals the SSM worker's |
| `test_get_kv_cache_configs_attention_free` L1894-1902 | CPU | two spec-less workers | | | | | | | | | | | both `num_blocks=1`, no groups; scheduler config equal |
| `test_scheduler_cache_includes_hybrid_mamba_state_from_ssm_worker` L1905-1925 | CPU | attention group + Mamba group, gate config has `KVCacheGroupSpec([], mamba_spec)` | | | | | | | | | | | scheduler groups equal the SSM worker's; gate's empty group untouched |

Notes on the matrix:
- The 32-token budget vs the 48-token prompt forces two prefill chunks for the long request while the short one is
  already decoding (comment L207), i.e. mixed batches and the decode-first reorder on every rank; the comparison covers
  prefill-end and cached-decode positions (4 generated tokens per request).
- `VllmRunner` (tests/conftest.py:901-989) injects `compilation_config={"cudagraph_capture_sizes": [4]}` when none is
  given (L942-947) and defaults `seed=0`, `block_size=16`, `disable_log_stats=True`; `enforce_eager=True` makes the
  capture sizes irrelevant.
- The Jamba test writes a FusedMoE tuned config for `(E=4, N=intermediate//4=64, "float32")` into `tmp_path` and points
  `VLLM_TUNED_CONFIG_FOLDER` there (L186-205; consumed at `fused_moe.py:1079`); the file name embeds the device name
  (`get_config_file_name` -> `get_device_name_as_file_name()`, `fused_moe.py:1035-1043`), so it is portable to any GPU.
  Comment L186: "The default MoE tile can exceed Ampere shared memory in FP32".
- `MambaCacheLayout.ssm_layer_indices` (L72-78) is a `worker_extension_cls` mixed into the worker
  (`vllm/v1/worker/worker_base.py:261-275`); it lists decoder-layer indices whose `get_kv_cache_spec()` entry is a
  `MambaSpec`. The expected `[[2], [], [0], [0, 2]]` follows from `mamba_sg.py:44` with rotation = Mamba **mixer**
  index (`jamba.py:342-349`): mixer 0 (layer 0) gates ranks 0,1; mixer 1 (layer 2) gates ranks 1,2.

### 1.3 What each test asserts (beyond agent A 10.1-10.2)

- CPU test: for every rotation and every rank, the chunk sent to each peer equals the peer's expected receive size
  (`split_sizes` symmetry, L57), same-role peers exchange nothing (L58-59), and each chunk is exactly the channel
  overlap `range(lo, hi)` after the `peer_order_shift` roll (L60-66); every rank is SSM in `tp - gate` rotations (L67);
  TP 8 roles at rotation 7 are `GSSSSSSG` (L68-69). It does not exercise `project()` values, `reduce()`, or any
  collective.
- `assert_matching_logits` (L81-92): `token_ids` equality is asserted **before** the logit comparison, so a single
  greedy flip fails the test regardless of RMSE; RMSE is computed from `logprob` fields that are raw logits here.
- Jamba rotated arm: asserts the ownership layout before generating (L240-246); the fixed arm asserts nothing about
  layout (the kv-cache unit tests cover the fixed shape).
- kv-cache unit tests: `generate_scheduler_kv_cache_config` must pick a worker **with** layers and union layer names
  per group index (`kv_cache_utils.py:1807-1824`); `num_gpu_blocks_override` must apply to workers with specs only
  (L2116-2142); gate worker: `num_blocks` shared, `kv_cache_tensors=[]`, group with `layer_names=[]`.

### 1.4 Launch mechanics and commands

- `multi_gpu_test` = `create_new_process_for_each_test()` (fork on CUDA, `tests/utils.py:1927-1948, 2010-2023`) plus
  marks `pytest.mark.distributed(num_gpus=n)` and `skipif(device_count() < n)` (L1999-2006). The `distributed` marker
  is registered (`pyproject.toml:104-113`), so no unknown-marker error. The child process runs the test body, exceptions
  are pickled back (L1709-1760).
- Autouse fixtures in `tests/conftest.py`: `init_test_http_connection` (L218), `cleanup_fixture` (L275, calls
  `cleanup_dist_env_and_memory` after each test), `dynamo_reset` (L303), `clean_gpu_memory_between_tests` (L1701,
  active only with `VLLM_TEST_CLEAN_GPU_MEMORY=1`). None needs network.
- `tests/utils.py:28` imports `anthropic` at module level; `anthropic >= 0.71.0` is in `requirements/common.txt:51` of
  both bases, so the base image should have it (inference: the image installs common.txt; verify with
  `python3 -c "import anthropic"` before the first run).
- No test needs `VLLM_ALLOW_INSECURE_SERIALIZATION` (string RPC through `worker_extension_cls`), no HF token, no
  `HF_HOME`. `tmp_path` lives under `/tmp` in the container.
- Memory: `gpu_memory_utilization=0.2` per rank; V1 refuses to start if the free memory on a device is below the
  requested fraction, so every visible GPU must be at least about 20 percent free (inference from the V1 memory
  profiler; the old container's idle server would violate this on its GPUs).

Commands inside `mmp-sg` after the branch is built (section 4.3), from `/workspace/vllm_fork`:

```
# CPU only (seconds): role/shard math and kv-cache configs
docker exec -w /workspace/vllm_fork mmp-sg python3 -m pytest -q tests/v1/e2e/general/test_mamba_sg_parallel.py -k rotation_keeps
docker exec -w /workspace/vllm_fork mmp-sg python3 -m pytest -q tests/v1/core/test_kv_cache_utils.py -k "cacheless_mamba_gate or attention_free or hybrid_mamba_state"

# 2 GPUs: Mamba fixture, TP 2, 1+1 fixed and rotated
docker exec -w /workspace/vllm_fork -e CUDA_VISIBLE_DEVICES=0,1 mmp-sg python3 -m pytest -q -x -s \
  "tests/v1/e2e/general/test_mamba_sg_parallel.py::test_mamba_ssm_gate_logits_match_tensor_parallel"

# 4 GPUs: Jamba fixture, TP 4, 2+2 fixed and rotated
docker exec -w /workspace/vllm_fork -e CUDA_VISIBLE_DEVICES=0,1,2,3 mmp-sg python3 -m pytest -q -x -s \
  "tests/v1/e2e/general/test_mamba_sg_parallel.py::test_jamba_ssm_gate_logits_match_tensor_parallel"

# Everything he counted (79 passed in sg-rotation-validation.json)
docker exec -w /workspace/vllm_fork -e CUDA_VISIBLE_DEVICES=0,1,2,3 mmp-sg python3 -m pytest -q \
  tests/v1/e2e/general/test_mamba_sg_parallel.py tests/v1/core/test_kv_cache_utils.py
```

With `CUDA_VISIBLE_DEVICES=0,1` the Jamba test is skipped (reason "Need at least 4 GPUs"), which pytest reports as a
skip, not a failure: check the summary line.

### 1.5 Random init vs real checkpoints

Nothing in the committed tests touches a real checkpoint or the network. Both GPU fixtures come from
`torch.random.fork_rng(devices=[]); torch.manual_seed(0); <Model>(config).save_pretrained(tmp_path)` (L107-109,
L182-184), so the weights depend on the installed transformers version's initialisers; that is harmless because every
comparison is TP vs split on the same saved weights. Random-init logits are small in magnitude, so the absolute 1e-4
threshold is relatively stricter than it would be on a real checkpoint whose logits are tens (inference; his real-model
fp32 RMSEs were 4e-6 to 8e-6 at logit RMS about 20). The real-checkpoint evidence is entirely in the manual JSONs
(agent D section 1).

### 1.6 Expected runtime (inference)

CPU tests: seconds. Each GPU test builds three engines (`mp` executor, tiny model, eager): process spawn, NCCL init
and memory profiling dominate, roughly 20-40 s per engine (his Jamba harness shows 4 s of init after a 7 s load for a
96 GiB model in eager mode, agent D 2.5); expect 1-3 min per GPU test, about 5 min for the two files.

---

## 2. The Jamba harness (`handover/hazem/harness/`)

### 2.1 Re-running `run.py`

- Arguments (`run.py:16-20`): positional `label` (output file `<label>.pt` next to the script, L110), `--split`
  (adds `enable_sg_parallel=True, tensor_parallel_gate_size=2, tensor_parallel_ssm_size=2`, L39-45), `--graphs`
  (`enforce_eager=False` plus `compilation_config={"cudagraph_capture_sizes": [1, 2, 4]}`, L52-53), `--model`
  (default the Jamba-v0.1 snapshot under `/tmp/huggingface/hub/...`, L11).
- Fixed engine config (L46-66): bf16, TP 4, `mp`, `worker_extension_cls="jamba_cache_inspector.CacheInspector"`,
  `gpu_memory_utilization=0.84`, `max_model_len=4096`, `max_num_batched_tokens=512`, `max_num_seqs=4`,
  `async_scheduling=False`, prefix caching on, chunked prefill on, `skip_tokenizer_init`, `logprobs_mode="raw_logits"`,
  `max_logprobs=-1`, `logits_processors=["fixed_continuation:FixedContinuation"]`.
- Per-rank layout assertion (L67-72): 4 attention layers on every rank, Mamba layers 0 on ranks 0-1 and 28 on ranks
  2-3 under `--split`, 28 everywhere otherwise. **This encodes fixed roles**; a rotated run would fail the assertion
  (each rank would own 14), so the harness cannot be used with `--sg-rotate-roles` without editing L70.
- Two passes, cold then warm (L86-108); the warm pass must show prefix-cache hits on the long prompt (L109).
- Environment: run with the harness directory as cwd so that `jamba_cache_inspector` (and the missing
  `fixed_continuation`) are importable by the parent and the forked workers (`resolve_obj_by_qualname`,
  `worker_base.py:261-275`); HF cache: in our container the model lives under `/hf`, so either edit `MODEL` (L11) or
  pass `--model /hf/hub/models--ai21labs--Jamba-v0.1/snapshots/9efd1157.../` **and** fix L22, which tokenises with the
  `MODEL` constant rather than `args.model` (`AutoTokenizer.from_pretrained(MODEL, local_files_only=True)`).
- Resources: 4 free A6000s at 84 percent (24.4-24.5 GiB of weights per rank under the split, agent D 2.5); each run
  about one minute plus load.
- Sequence that produced `jamba-sg-validation.json`: `run.py tp4-eager`, `run.py split-eager --split`,
  `run.py tp4-graphs --graphs`, `run.py split-graphs --split --graphs`, then `compare.py split-eager split-graphs`.

### 2.2 The missing `fixed_continuation:FixedContinuation`

It is loaded by fully-qualified name (`vllm/v1/sample/logits_processor/__init__.py:128-133`: `module:qualname`) and
must subclass `LogitsProcessor` (`interface.py:60-100`) with:
- `__init__(self, vllm_config, device, is_pin_memory)`;
- `update_state(self, batch_update)`: consume `BatchUpdate.removed / added / moved` where `AddedRequest =
  (index, SamplingParams, prompt_tok_ids, output_tok_ids)` (`interface.py:24-27`); keep per-row the
  `params.extra_args["continuation"]` list (set by `run.py:81`) and the **reference** to `output_tok_ids`, which the
  engine appends to, so the position in the continuation is `len(output_tok_ids)`;
- `apply(self, logits)`: for each tracked row set every logit to `-inf` except `continuation[len(output_tok_ids)]`;
- `is_argmax_invariant()` returning `False`; optionally `validate_params`.
The in-repo `DummyLogitsProcessor` (`tests/v1/logits_processors/utils.py:53-99`) does exactly this for a fixed
`target_token` using `process_dict_updates`; the substitute differs only in indexing a list by the number of tokens
generated so far. The recorded logits are `raw_logits` (pre-processor), so the forcing does not contaminate the
measurement; `run.py:96` asserts the emitted tokens equal the continuation, which is the check that the processor
worked. The same module was presumably used by the producers of `mamba-asymmetric-split-rmse.json` and
`fp32-mamba-jamba-tp-rmse.json`, whose schemas carry `fixed_continuation_token_ids` (inference).

### 2.3 What `compare.py` reports

Per layout named on the command line, against `tp4-graphs.pt` if the name contains "graphs" else `tp4-eager.pt`
(L41-42), after asserting identical prompts/continuations and shape `(18, 65536)` (3 prompts x 6 positions, L48-56):
`logits_rmse`, `relative_rmse` (RMSE / RMS of the reference), `max_absolute_error`, `top_tokens_matched` (argmax
agreement count out of 18), `token_positions`, `vocabulary_size`, `cached_tokens`, for `cold` and `warm`, plus the
layout's own `warm_vs_cold` and each reference's `warm_vs_cold` (L44-61). All in float64. **No threshold, no exit
status**; the JSON goes to the hard-coded `/mnt/data/jamba-sg-validation.json` (L63) and stdout. Agent D 1.3 has the
numbers and why bf16 makes them inconclusive.

### 2.4 `jamba_moe_compat`: not needed on a fresh build

`register()` (`jamba_moe_compat.py:5-7`) patches `ops.topk_softmax` only if the compiled schema's last argument is
named `is_padding`. In H, B and F the schema is the same six-argument
`topk_softmax(Tensor! topk_weights, Tensor! topk_indices, Tensor! token_expert_indices, Tensor gating_output, bool renormalize, Tensor? bias) -> ()`
(`csrc/libtorch_stable/moe/torch_bindings.cpp:8-11`, `diff -q` identical between H and B; F has the same text at its
L9-11), and the Python wrapper passes exactly those six (`vllm/_custom_ops.py:2298-2313`, identical in F). So a
from-source build of 3034c8d38 in `mmp-sg` has no mismatch; the shim (and the 372 MB `moe-original.abi3.so` backup)
belong to his container's foreign `_moe_C` extension only. If copied anyway it is a no-op, but it should not be.

`jamba_cache_inspector.py` (`CacheInspector.jamba_cache_layout`) is portable as-is and is the template for the
ownership check in section 4.4.

---

## 3. Coverage map

Columns: committed tests (H); his manual JSON validations (agent D section 1, bring-up trail 1.8, harness logs 2.5);
our `scripts/sg/smoke_sg.py` (runs **our** `mmp/sg` code with `enable_mamba_sg`, not his; what it would cover after
the section 4.4 rewrite is in parentheses).

| property | committed tests | his manual validations | our smoke_sg.py |
|---|---|---|---|
| fp32 parity vs TP | covered: fixtures, TP2 1+1 and TP4 2+2, fixed and rotated, eager, prefix caching off, RMSE < 1e-4 | covered: Mamba-2.8B all four layouts vs TP1/2/4 (3.9e-6 to 6.8e-6); Jamba-v0.1 1+1, 2+2 (5.8e-6 to 8.0e-6); 12-head Jamba fixture all layouts | not (bf16 only) |
| bf16 parity vs TP | not | partly: Mamba-2.8B 1+1 / 2+2 / 1+2 / 2+1 (rel. RMSE 0.4-0.6 percent, 17-18 of 18 greedy tokens), no threshold; Jamba 2+2 inconclusive (within prefix-cache noise); Nov 21-22 bring-up 1+1 / 1+2 / 2+2 | covered for our code (TP2 1+1, first-token 32/32, max dlogp 0.11); (after rewrite: same on his code) |
| CUDA graphs on | not (`enforce_eager=True` both tests) | partly: bf16 Mamba 1+1 graphs vs TP2 eager; Jamba bf16 2+2 graphs vs TP4 graphs (cold/warm); fp32 fixtures 2+2 graphs fixed vs rotated; capture sizes [1,2,4] only; `FULL_AND_PIECEWISE` in logs | not (`enforce_eager=True`) |
| prefix caching on | not (off in both GPU tests, L133 / L231) | partly: Jamba bf16 cold/warm (inconclusive); rotation fixtures fp32 with an **unexplained 5.4e-4 to 8.9e-4 TP-vs-split gap** on the 118-token prompt (3e-7 with it off) | not set (vLLM default for Mamba models, unverified) |
| chunked prefill / mixed batches | covered: 32-token chunks, long prompt still prefilling while the short one decodes, on every rank | covered: all JSON methods state chunked prefill; harness 512-token chunks with a 2208-token prompt | partly: default on; 128-token prompts fit one chunk, mixed batches arise only from the waves workload |
| real checkpoint Mamba-2.8B | not | covered: fp32 and bf16, all four layouts, eager; bf16 graphs 1+1; capacity with rotation | covered for our code (bf16, TP2) |
| real checkpoint Falcon-Mamba-7B | not | **not** (no vLLM run anywhere) | not (selectable via `SG_MODEL`, never run) |
| real checkpoint Jamba-v0.1 | not | covered: fp32 1+1 / 2+2; bf16 2+2 eager and graphs; per-rank cache layout; capacity; EP null result | not |
| concurrency above 4 | not (`max_num_seqs=2`) | partly: capacity probes with 20-43 resident requests (`max_num_seqs 256`) measure preemptions only, outputs unchecked | partly: `max_num_seqs 8`, 32 prompts, repeat determinism and first-token agreement (our code) |
| long generations / drift | not (4 tokens) | not (at most 8 decode steps; 6 forced continuation tokens) | partly: 128 tokens bf16, full-sequence identity informational (15/32 TP-vs-SG, same as TP-vs-TP noise) |
| rotation parity (fixed vs rotated) | covered on fixtures (fp32) | covered on fixtures (fp32: 2e-7 to 3e-7; Jamba graphs 2.3e-5; one 8.9e-4 outlier with prefix caching) | not |
| rotation on real checkpoints | not | partly: capacity only (Mamba 20 -> 42 resident at 256 MiB/rank, Jamba 25 -> 25); **no logits** | not |
| uneven roles (1+2, 2+1, 2+6) | partly: CPU index math only (2+6, 1+2, 2+1); no GPU test | covered on Mamba-2.8B fp32 and bf16 (1+2, 2+1 vs TP1, eager); bf16 3-layer fixture 1+2; rotation fixtures 1+2 / 2+1 fp32 | not |
| speculative decoding | not (rejected: `vllm/config/vllm.py:934-943`) | not | not |
| LoRA | not (rejected, same lines) | not | not |
| scheduler / kv config consistency across heterogeneous workers | covered: 3 unit tests + Jamba ownership RPC | covered: harness cache-layout asserts; `cache_group_layers` in the EP JSON | covered for our code (`rank_groups`); vacuous for his code until rewritten (4.4) |
| split-vs-TP performance (Dec code) | not | not usable (one unlabelled AIPerf configuration, agent D section 3) | partly: tokens/s printed from a shared-GPU run, not a measurement |

Gaps, in one list: bf16 and graph-mode results have no pass criterion; prefix caching on is both the vLLM default
case and the one with an open discrepancy; Falcon-Mamba untouched; rotation accuracy only on fixtures and never in bf16;
no run with outputs checked above 4 resident sequences or beyond 8 generated tokens except our bf16 smoke test (on our
code); no performance data for the Dec implementation.

---

## 4. Integration into our `vllm_fork` and the `mmp-sg` container

### 4.1 Every dependency pin and build-relevant change between ee0da84 (v0.24.0) and 3034c8d38

Source: `git -C /tmp/pace-vllm-fork diff ee0da84..3034c8d38 --stat -- requirements pyproject.toml CMakeLists.txt setup.py`
(19 files; the bulk is `requirements/test/*.txt` lock files) plus `-- cmake/`. Line numbers are in H.

| file | change | relevance to `mmp:sg-src` (base image `vllm/vllm-openai:v0.24.0`: python 3.12, torch 2.11.0+cu130, CUDA 13.0) |
|---|---|---|
| `requirements/cuda.txt:7-10` | `torch==2.11.0`, `torchaudio==2.11.0`, `torchvision==0.26.0` **unchanged** | the image's torch matches; `pyproject.toml` `[build-system]` still `torch == 2.11.0` |
| `requirements/cuda.txt:11-12` | new `torchcodec >= 0.14`, `PyNvVideoCodec==2.0.4` | video decoding only (`vllm/multimodal/video.py:35, 212-222`), imported behind `check_torchcodec_available()` (`vllm/utils/import_utils.py:557-567`); not on the Mamba/Jamba path |
| `requirements/cuda.txt:14-15` | `flashinfer-python` / `flashinfer-cubin` 0.6.12 -> 0.6.13 | no version gate in `vllm/utils/flashinfer.py` (only a cuDNN minimum at L1014); the only reference is a comment in `flashinfer_all_reduce.py:114`. On the A6000 FlashInfer is used for top-k/top-p sampling (harness log line 41) and would serve Jamba attention only if FLASH_ATTN were unavailable (log line 44 shows FLASH_ATTN); a 0.6.12 install is tolerable (inference) |
| `requirements/cuda.txt:20` | new `nvtx==0.2.15` | imported only under `VLLM_NVTX_SCOPES_FOR_PROFILING` (`vllm/v1/utils.py:755-760`) |
| `requirements/cuda.txt:29` | `tokenspeed-mla` 0.1.2 -> 0.1.8 (Linux marker) | MLA backends only |
| `requirements/cuda.txt:32` | `humming-kernels[cu13]` 0.1.6 -> 0.1.10 | lazy exports (`vllm/utils/humming.py:5-12`) |
| `requirements/common.txt` | `llguidance` adds s390x marker; `diskcache == 5.6.3` **removed**; `mistral_common[image]` 1.11.3 -> 1.11.5; `transformers >= 5.5.3`, `tokenizers >= 0.21.1`, `anthropic >= 0.71.0` (L10-11, L51) unchanged | `mistral_common` is imported at module level only in Mistral/Pixtral/Voxtral modules; nothing on our path. `anthropic` matters because `tests/utils.py:28` imports it |
| `requirements/build/cuda.txt` (unchanged in the diff; `requirements/build.txt` does not exist) | `cmake>=3.26.1 ninja packaging>=24.2 setuptools>=77.0.3,<81 setuptools-scm>=8 setuptools-rust>=1.9.0 torch==2.11.0 wheel jinja2>=3.1.6 regex build protobuf` | our `docker/sg/Dockerfile:35-36` installs all of these except `build` (not needed for `pip install --no-build-isolation -e .`) and `protobuf` (a vLLM runtime dependency already in the image, inference) |
| `requirements/build/cpu.txt`, `requirements/cpu.txt`, `rocm.txt`, `tpu.txt`, `xpu.txt`, `kv_connectors.txt` | index-url and marker edits | not applicable |
| `requirements/test/cuda.in` | `transformers==5.5.3` -> `5.13.1`, `peft` bump, `torchcodec`, `cohere_melody`, `-r ../common.txt` | test lock only; the two test files need nothing beyond `pytest`, `transformers` (`MambaConfig`, `JambaConfig` exist in any 5.x), `tblib` (Dockerfile:36) |
| `pyproject.toml:129-134` | typos excludes renamed for the reorganised `rust/src/parser/...` crate | `_rust_tool_parser` is rebuilt by cargo; first build fetches crates (network) |
| `CMakeLists.txt:71` | `TORCH_SUPPORTED_VERSION_CUDA "2.11.0"` unchanged | no "torch version mismatch" warning in our image |
| `CMakeLists.txt:73-80, 187, 200` | `TORCH_NIGHTLY` handling of the version warning | irrelevant |
| `CMakeLists.txt:152-165`, `setup.py:780, 1108` | new pure-C++ extension `fs_io_C` (`csrc/fs_io.cpp`, 2 KB), Python >= 3.11 | builds trivially; imported behind `try/except ImportError` in `vllm/v1/kv_offload/tiering/fs/manager.py:25-30` |
| `CMakeLists.txt:388-412` | `_C_stable_libtorch` source list: `cuda_view.cu` and `cuda_utils_kernels.cu` moved out of the CUTLASS-conditional list into the main list, `ngram_embedding_kernels.cu` (L393, 4 KB) added, duplicate `cache_kernels.cu` and `paged_attention_v{1,2}.cu` entries removed, `TORCH_TARGET_VERSION` (2.11) now set unconditionally for `_C_stable_libtorch` and `_moe_C_stable_libtorch` | compiled for `TORCH_CUDA_ARCH_LIST=8.6` like the rest; nothing arch-gated |
| `CMakeLists.txt:439` | `CUTLASS_REVISION "v4.4.2"` **unchanged** (F L407) | the cached CUTLASS in `/build/vllm_fork-deps` is reused |
| `cmake/external_projects/vllm_flash_attn.cmake:42` | `GIT_TAG` 803020a -> bb9a72e | FetchContent re-downloads vllm-flash-attn and recompiles `_vllm_fa2_C` (and the FA3 target) on the first build: **network needed**, the longest part of the rebuild |
| `cmake/external_projects/flashmla.cmake`, `fmha_sm100.cmake` | tags a6ec2ba -> a8f794d, fee7831 -> 2e63ec3 | gated to 9.0a / 10.x archs (`flashmla.cmake:57-68`); skipped for 8.6 |
| `cmake/external_projects/qutlass.cmake:57-83` | unchanged | `_qutlass_C` is built only for 10.0 / 12.0 archs; on sm_86 the optional import in `vllm/platforms/cuda.py:222-230` logs the known harmless warning (`docs/dev_workflow.md:59`) |
| `cmake/cpu_extension.cmake`, ROCm sections, `csrc/rocm/skinny_gemms_int4.cu` | | not applicable |
| `setup.py:1260-1262` | new `deepstream` extra | optional |

Not in the diff but relevant: his branch itself adds **no C++/CUDA** (17 Python files, `git diff --stat
3034c8d38..HEAD`), so a stock build of the base is sufficient, and `build_vllm.sh:22` installs with `--no-deps`, so
none of the new runtime pins is pulled in or checked.

### 4.2 Verdict

Our image can build and run his base as-is: same torch and CUDA toolchain, no new build dependency, all new runtime
pins optional and off the Mamba/Jamba import path, test imports satisfied (`anthropic` in common.txt, `pytest` and
`tblib` in the Dockerfile). Three caveats:
1. The first build needs network access (vllm-flash-attn tag, cargo crates for the reorganised Rust parser); it will
   add a second vllm-flash-attn checkout under `/build/vllm_fork-deps`.
2. `SETUPTOOLS_SCM_PRETEND_VERSION=0.24.0` (`docker/sg/Dockerfile:44`, `docker/sg/build_vllm.sh:18`) will label the
   build `0.24.0` although the code is 3034c8d38 (his container reports `0.1.dev18776+g3034c8d38`); `vllm.__version__`,
   log headers and the OpenAI `system_fingerprint` will carry the wrong label. Cosmetic, but it will confuse result
   provenance unless the variable is set to something distinctive for this checkout.
3. The verification step at `build_vllm.sh:24-32` lists the `.so` files; `fs_io_C.abi3.so` is the one new entry to
   expect.

### 4.3 Steps and expected duration

1. In the `vllm_fork` submodule on guppy, check out `hazem/switch-ssm-gate` (it exists on our fork remote as
   `origin/hazem/switch-ssm-gate` per `git -C /tmp/pace-vllm-fork branch -a`; it is a branch off 3034c8d38, so none of
   our `mmp/sg` changes are on it and no merge is involved). This is a plain branch switch of the working tree the
   container mounts; `docs/dev_workflow.md:19-33` describes the mechanics. (Not done here: the local trees are
   read-only for this pass.)
2. `docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh`: incremental against the existing build dir and ccache;
   expect 20-30 min (inference: the first build of `mmp/sg` took 19 min with 336 steps, `dev_workflow.md:57-59`; the
   new base adds the FA re-fetch and recompile, `fs_io_C`, `ngram_embedding_kernels.cu`).
3. Confirm the extension list printed by the post-build check (expect `fs_io_C.abi3.so` added) and the `_qutlass_C`
   warning unchanged.
4. Run the CPU tests, then the 2-GPU test, then the 4-GPU test (section 1.4), then the rewritten smoke test (4.4).
5. Python-only edits on the branch need no rebuild (`build_vllm.sh:5`).

### 4.4 What `scripts/sg/smoke_sg.py` must change

Flags (`smoke_sg.py:36`): `enable_mamba_sg=(mode == "sg")` does not exist on his branch (pydantic rejects unknown
fields, so `LLM(...)` fails at construction). Replacement for TP 2: `enable_sg_parallel=True,
tensor_parallel_ssm_size=1, tensor_parallel_gate_size=1`, plus a third mode or flag for `sg_rotate_roles=True`; for a
TP 4 variant `2, 2`. Validation that will bite: both sizes required and summing to TP (`vllm/config/parallel.py:448-470`),
`d_inner` divisible by both (`vllm/config/model.py:1222-1249`; 5120 for Mamba-2.8B, 8192 for Falcon-Mamba-7B), no LoRA /
speculative config (`vllm/config/vllm.py:934-943`).

Rank check (`smoke_sg.py:27-31, 62-65`). Our criterion "fail if any rank has 0 groups or a None threshold" was written
for our fix (gate mixer registers the same spec). His design is different: gate mixers (`MambaMixerGate`, a
`PluggableLayer` without `MambaBase`, `mamba_mixer_gate.py:15-16`) register **no** KV-cache spec, and the heterogeneity is
absorbed in the cache-config planner and the runner:
- `_project_kv_cache_groups_to_worker` keeps a group per global group with the worker's (possibly empty) layer list
  (`kv_cache_utils.py:2027-2031`), and the early return keeps those groups on workers without layers
  (`kv_cache_utils.py:1361-1367`), so a pure-Mamba gate rank reports **1** group with `layer_names=[]`, a Jamba gate rank
  reports the attention group(s) plus an empty Mamba group; group indices stay aligned with the scheduler
  (`kv_cache_utils.py:1807-1824`).
- `num_blocks` is the minimum over workers **with** specs and is copied to every worker (`kv_cache_utils.py:2172-2185`),
  so the gate rank's placeholder `num_blocks=1` is overwritten.
- `reorder_batch_threshold` on every rank includes Mamba1's threshold (1, `mamba_attn.py:81`) when SG is on
  (`gpu_model_runner.py:7086-7109`), so gate ranks reorder like SSM ranks.
Therefore `g[1] == 0 or g[2] is None` can never trigger on a Mamba or Jamba model under his code; the check passes
without testing anything. The invariant the code actually establishes, and which the smoke test should assert:
1. `len(kv_cache_config.kv_cache_groups)` identical on all ranks, and for each index the same `kv_cache_spec` type and
   page size;
2. `kv_cache_config.num_blocks` identical on all ranks;
3. `reorder_batch_threshold` identical and not None on all ranks;
4. ownership partition: for every Mamba layer the set of ranks whose `get_kv_cache_spec()` contains it has exactly
   `tensor_parallel_ssm_size` members and the union over ranks is the full layer set. Fixed roles: SSM ranks own every
   layer, gate ranks none (`mamba_sg.py:44` with rotation 0). Rotated: rank `r` owns layer `L` iff
   `(r - L) % tp >= gate_size` with `L` the layer index for Mamba (`models/mamba.py:140-152`) and the Mamba-mixer index
   for Jamba (`models/jamba.py:342-349`). For Mamba-2.8B (64 layers): 1+1 rotated -> 32 layers per rank; 2+2 fixed ->
   ranks 2,3 own 64, ranks 0,1 own 0; 2+2 rotated -> 32 per rank.
5. `kv_cache_tensors == []` on ranks that own no layer (`test_kv_cache_utils.py:1880-1883`).
Attribute names are unchanged on his branch: `worker.model_runner.kv_cache_config` (set in `initialize_kv_cache`,
`gpu_model_runner.py:566, 1053`), `worker.model_runner.reorder_batch_threshold` (L867), `worker.rank`
(`gpu_worker.py:371`). The function-based `collective_rpc(rank_groups)` still requires
`VLLM_ALLOW_INSECURE_SERIALIZATION=1` (`vllm/v1/serial_utils.py:214-224`, already in the docstring at L4-5); the
alternative is a `worker_extension_cls` with string RPCs like the test's `MambaCacheLayout` (test L72-78) or his
`CacheInspector`, which requires `/workspace/scripts/sg` to be importable in the worker processes. Expected values in
the docstring (L9-11: "(1, 1) on both ranks") and in `docs/e2_sg_closeout.md:21` describe our fix and must not be
reused as the pass condition for his code.

The waves workload, the repeat criterion and `--compare` (L40-56, L72-80) carry over unchanged; `--mode tp` is
unaffected.

---

## 5. Server flags and the benchmark protocol

### 5.1 Flags he used or would use

CLI names (`vllm/engine/arg_utils.py:1018-1030`, fields `vllm/config/parallel.py:124-131`): `--enable-sg-parallel`,
`--sg-rotate-roles`, `--tensor-parallel-ssm-size`, `--tensor-parallel-gate-size`; all four also exist as `LLM(...)`
keyword arguments (`EngineArgs` fields L474-477). Validation order: parallel-config sum and presence
(`parallel.py:448-470`), architecture / `model_impl` / divisibility (`model.py:1222-1249`, accepted architectures
`MambaForCausalLM`, `FalconMambaForCausalLM`, `JambaForCausalLM`), LoRA / speculative / v2-runner exclusion
(`vllm.py:934-943`). Branch process groups are created only for TP > 2 (`parallel_state.py:1829-1852`, with
`use_device_communicator=False`), so the 1+1 case has no branch collective at all.

| source | configuration |
|---|---|
| committed e2e tests (section 1.2) | `mp` executor, fp32, `enforce_eager`, prefix caching off, chunked prefill 32, `max_num_seqs` 2, `max_model_len` 64, `gpu_memory_utilization` 0.2, `logprobs_mode raw_logits`, `max_logprobs -1`, `skip_tokenizer_init`; Jamba adds `async_scheduling=False` and `worker_extension_cls` |
| `harness/run.py:46-66` | bf16, TP 4, 2+2 fixed, `mp`, eager or `cudagraph_capture_sizes [1,2,4]`, `gpu_memory_utilization` 0.84, `max_model_len` 4096, `max_num_batched_tokens` 512, `max_num_seqs` 4, `async_scheduling=False`, prefix caching **on**, chunked prefill on, `logits_processors` |
| validation JSONs (agent D 1.4-1.6) | fp32 with TF32 off, eager, CPU offload 16 GiB/rank for Jamba fp32, capacity probes with 256 MiB KV per rank, `max_num_batched_tokens` 4096, `max_num_seqs` 256, prefix caching off (capacity) or on (fixtures) |
| Dec 6 AIPerf server (`server_metrics_export.json`, agent D section 3) | `max_model_len` 4096, `gpu_memory_utilization` 0.92, `enable_prefix_caching False`, `mamba_cache_mode none`, `block_size` 160, `mamba_block_size` 4096, `kv_offloading_backend native`; TP size, SG flags and dtype **not recorded** |
| handover section 7 serve line | `vllm serve state-spaces/mamba-2.8b-hf --tensor-parallel-size 4 --enable-sg-parallel --tensor-parallel-ssm-size 2 --tensor-parallel-gate-size 2 [--sg-rotate-roles] --max-model-len 4096 --dtype bfloat16` |

`async_scheduling=False`: his config does not disable async scheduling for SG (the auto-disable branches in
`vllm/config/vllm.py:1050-1095` are pooling, speculative decoding, executor support and ROCm DeepEP; `mp` supports it),
and the Mamba e2e test leaves it at the default and passes, so SG does not require it. He forced it off only where
logits are compared on real Jamba; (inference) to make admission deterministic, consistent with his
`initial_scheduling_diagnostic` note that uncontrolled runs chunked differently. Open question 2.

### 5.2 Mapping onto `docs/sg_one_collective_design.md` section 8

| protocol item (section 8) | with his code |
|---|---|
| `vllm serve <model> --tensor-parallel-size 4 [--mamba-split-ssm-gate 3+1 \| --enable-mamba-sg]` | `--enable-sg-parallel --tensor-parallel-ssm-size S --tensor-parallel-gate-size G [--sg-rotate-roles]`; `--enable-mamba-sg` ("old SG 2+2") is our `mmp/sg` code and needs its own build (or the `mmp:sg-replica` image) |
| cells TP-4 stock, 3+1, 2+2, 1+3 | **3+1 and 1+3 are rejected** for both real models (5120 % 3 and 8192 % 3 are nonzero, `model.py:1244-1249`); feasible: TP-4 stock, 2+2 fixed, 2+2 rotated; at TP 2: stock vs 1+1 fixed vs 1+1 rotated. A 1+3 / 3+1 cell needs a padded-shard variant that does not exist (agent A open question 7) |
| CUDA graphs on | under SG the runner pins `min_cg_support = UNIFORM_BATCH` on every rank (`gpu_model_runner.py:7037-7040`), the same class as stock Mamba1 (`mamba_attn.py:82`), so decode-only batches run FULL graphs and mixed batches run piecewise (`FULL_AND_PIECEWISE` in the harness logs, line 10); capture sizes must cover the concurrency sweep (his harness used [1,2,4]; the default list applies if `--compilation-config` is omitted). Graph mode has no correctness evidence beyond bf16 Mamba 1+1 and fp32 fixtures (section 3) |
| `--max-num-seqs` at least the largest concurrency (128) | nothing of his ran with more than 4 resident sequences and checked outputs; capacity probes reached 42 (rotated) with preemption counts only; rotated roles roughly double Mamba state capacity at a fixed KV budget (agent D 1.5) |
| `NCCL_P2P_LEVEL=SYS` for every configuration | orthogonal: his exchange is `torch.distributed.all_to_all_single` on the TP device group (`mamba_sg.py:113-119`) and the branch all-reduce is raw `torch.distributed.all_reduce` on groups created with `use_device_communicator=False` (`parallel_state.py:1829-1852`), so none of vLLM's custom all-reduce paths is involved for the SG collectives; TP-4 stock still uses them (log line 38: PyNCCL) |
| prefix caching (not stated in section 8) | vLLM's default decides; his tests run with it off, the harness with it on, and the only TP-vs-split discrepancy above 1e-4 appeared with it on (agent D 1.5). The protocol needs an explicit choice; blocker 1 |
| models Mamba-2.8B, then Falcon-Mamba-7B | Falcon-Mamba is accepted by the architecture check (`model.py:1227-1231`, RMSNorm path in `MambaMixerSSM` via `use_rms_norm`, `models/mamba.py:88-89`) but has never been run under his code |
| client: `--osl 128`, `ignore_eos:true`, `temperature:0`, completions, concurrency 1/8/32/128, 512 requests per cell, two trials | his scripts: `--osl 512`, `temperature:0` (+ `min_tokens:1` on Dec 11), no `ignore_eos` (3 of 1536 requests hit EOS on Dec 6), one pass of the dataset or `--request-count 960`, a single sweep over 10 concurrencies; see 5.3 |
| metrics | same AIPerf metrics; his artifacts additionally scrape `/metrics` (`server_metrics_export.*`), which is how the Dec 6 server config was recovered |

### 5.3 AIPerf: his 0.14.0 usage vs our 0.11.0 usage

Sources: his two scripts (`handover/hazem/launch/*.sh`), the recorded CLI of the Dec 6 run
(`profile_export_aiperf.json` -> `run_info.cli_command`, `aiperf_version 0.14.0`), our protocol
(`docs/NOTES.md:274-281`, `docs/sg_one_collective_design.md` section 8), the AIPerf 0.12-0.14 release notes and the
current `docs/cli-options.md` on the project's `main` branch (fetched 2026-12-15). `aiperf` is not installed on
etracker1, so the 0.11.0 option set could not be re-verified locally; statements about "still exists" refer to the
current reference, not to 0.14.0 specifically (marked where it matters).

| topic | ours (0.11.0) | his (0.14.0) | notes |
|---|---|---|---|
| dataset | `--custom-dataset-type speed_bench_throughput_1k --input-file /home/adutt/masarani/speed-bench/throughput_1k.jsonl` (local file) | `--public-dataset speed_bench_throughput_1k` (Dec 6; downloads `nvidia/SPEED-Bench` from HF, cache relative to cwd, `jamba-sg-tp-speedbench.experiment.sh:7, 16`); `--public-dataset spec_bench` (Dec 11) | 0.14.0 notes: "SPEED-Bench restored as a first-class `--public-dataset`", plus `_low_entropy/_mixed/_high_entropy` variants; `--public-dataset` and `--custom-dataset-type` are mutually exclusive; the custom type `speed_bench_throughput_1k` still exists in the current reference, so our local-file form remains valid; `--input-file` now also accepts `hf://`, `s3://`, `https://` |
| run length | `--request-count 1536 --warmup-request-count 20` | none on Dec 6 (one full pass: "benchmark-suite datasets default to one full pass", 0.14.0); `--request-count 960` on Dec 11, dropped if the caller passes any run-length option (`jamba-sg-tp.experiment.sh:12-19`) | `--request-count` (alias `--num-requests`) and `--warmup-request-count` (alias `--num-warmup-requests`) exist in the current reference; both accept comma lists for sweeps |
| concurrency | one value per invocation, separate result dirs per cell | `--concurrency 4` (Dec 6); `--concurrency 1,2,4,8,16,32,64,128,256,512` (Dec 11) | a comma list is a sweep in one invocation (current reference); verify on 0.14.0 by `aiperf profile --help` before relying on it (unverified for the exact version) |
| output length | `--osl 128`, `ignore_eos:true` (synthetic series) or **no** `ignore_eos` (SPEED-Bench series, NOTES.md:279) | `--osl 512`, no `ignore_eos`; `min_tokens:1` on Dec 11 | `--osl` is an alias of `--output-tokens-mean`; the README's known issue says OSL is not guaranteed without `ignore_eos` / `min_tokens` via `--extra-inputs`. His Dec 6 payloads carried `max_tokens: 512`; the current reference says OSL is sent as `max_completion_tokens` unless `--use-legacy-max-tokens` is given, so the payload field may differ between 0.14.0 and newer versions (unverified) |
| endpoint | `--endpoint-type completions --endpoint /v1/completions --streaming --tokenizer <id>` | `--endpoint-type completions --streaming`, model id discovered from `/v1/models` with `jq` (`...speedbench.experiment.sh:49-57`) | `--endpoint` is an alias of `--custom-endpoint` and redundant with `--endpoint-type completions`; `--tokenizer` defaults to the model name |
| UI / artifacts | default dashboard; results parsed from the box-drawn tables in `aiperf.log` (NOTES.md:282) | `--ui simple` (Dec 11, after 24,801 dashboard `LookupError` lines in the detached Dec 6 run, agent D section 3); `--output-artifact-dir <dataset>_<UTC>`; `profile_export_aiperf.{json,csv}`, `server_metrics_export.*` | `--ui` is an alias of `--ui-type` (`dashboard`, `simple`, `none`); 0.14.0 also changed `--export-level raw` to imply `outputs.json`; metrics should be read from `profile_export_aiperf.json`, not the log tables |
| new in 0.12-0.14 (not used by either side) | | | `--per-chunk-usage` (0.13.0, fixes per-user TPS inflation from a bundled first chunk), `--system-prompt`, scenario CLI, `AIPERF_ENDPOINT_REQUEST_ID_FIELD` |

Worth adopting from his scripts: `--ui simple` for detached runs; model discovery from `/v1/models` and the
reachability check; UTC-stamped `ARTIFACT_DIR`; input validation of `DATASET` / `CONCURRENCY` / `OUTPUT_TOKENS`
(`...speedbench.experiment.sh:20-31`); pinning `aiperf>=0.14,<0.15` in a dedicated venv (L38-41). Worth keeping from
ours: `ignore_eos:true`, `--osl 128`, explicit `--request-count` and warmup, one concurrency per invocation if
comparability with the Aug campaign (0.11.0) matters, `NCCL_P2P_LEVEL=SYS` recorded with the server command. Either
way the server configuration (TP, SG flags, dtype, graphs, prefix caching) must be written into the artifact directory
by the launcher, since nothing in AIPerf's output records it (agent D section 3, the reason the Dec 6 run is unusable).

---

## 6. Portable pieces from the Nov 22 tests (`hazem/ssm-gate-split`, 5ff671d)

Read with `git -C /tmp/pace-vllm-fork show hazem/ssm-gate-split:<path>`. None of the Nov 22 symbols survives in
the Dec code: `get_mamba_sg_tp_info`, `_MAMBA_SG_TP_SIZES`, `_MAMBA_BRANCH_TP`, `mamba_split_all_reduce_product`,
`enable_mamba_sg_tp`, `tensor_parallel_size_gate/ssm` all return nothing in `grep -rn` over H `vllm/`.

| Nov 22 test | what it checks | Dec counterpart | portability |
|---|---|---|---|
| `tests/distributed/test_mamba_sg_tp_rank.py::test_logical_split` (L18-37) | role, branch rank and branch size per TP rank for `(gate, ssm)` in {(2,2), (1,4), (4,1), (4,2), (2,4)} via `_MAMBA_SG_TP_SIZES` and a `SimpleNamespace` `_TP` | `MambaSGExchange.__init__` (`mamba_sg.py:38-56`): `is_gate`, `tp_rank`, `tp_size`; `get_tensor_model_parallel_gate_rank/ssm_rank(rotation)` (`parallel_state.py:2103-2121`) | superseded: `test_mamba_sg_rotation_keeps_shards_aligned` uses the same monkeypatch technique and also covers rotation; the Nov 22 cases (1+4, 4+1, 4+2, 2+4) would only be extra parametrizations of the role string check |
| `::test_lifecycle_and_conflicting_config` (L40-79) | `_MAMBA_BRANCH_TP` created by `ensure_model_parallel_initialized`, `ValueError("Mamba")` when the config no longer matches, cleanup in `destroy_model_parallel` | `_MAMBA_BRANCH_GROUPS` filled in `initialize_model_parallel` only for TP > 2 (`parallel_state.py:1829-1852`), destroyed and cleared in `destroy_model_parallel` (`parallel_state.py:2131-2134`); **no** conflict check exists in Dec | the cleanup half ports (assert the list is empty after destroy; needs a mock `init_model_parallel_group`); the conflict half has no Dec counterpart |
| `::test_signed_product_matches_channels_across_uneven_shards` (L82-119) | CPU emulation of the Nov 22 exchange: monkeypatches `torch.distributed.all_reduce` to record and sum packets, checks the signed log-domain product equals `gate * ssm` per channel in bf16 for uneven `(gate_tp, ssm_tp)` | the exchange is now `all_to_all_single` + `send * recv` + roll in `MambaSGExchange.project` (`mamba_sg.py:96-140`); the function it tests is gone | not applicable as-is. The technique (monkeypatch the collective, run every rank's shard sequentially) is the only CPU route to a **value-level** check of `project()`, which Dec lacks: the Dec CPU test checks indices only (test L50-66). `project()` has a CPU branch for the uneven fp32 accumulation (`mamba_sg.py:127-133`, `current_platform.is_cuda()` false) but `make_out_proj` builds a `RowParallelLinear` that needs the TP group, so more monkeypatching than the Nov 22 test needed |
| `tests/config/test_mamba_sg_tp.py::test_defaults` (L12-13) | `enable_mamba_sg_tp` default False | `ParallelConfig.enable_sg_parallel` default False (`parallel.py:124`) | ports with a rename |
| `::test_valid_split` (L16-31) | accepted `(tp, gate, ssm)`: (3,1,2), (4,2,2), (6,4,2), (6,2,4), (5,3,2), (2,1,1), **(1,1,0)** | `parallel.py:448-470` accepts any positive pair summing to TP; `Field(ge=1)` on both sizes (`parallel.py:128-130`) | ports with renames, except `(1,1,0)`: a zero role size is now a pydantic `ValidationError` (a `ValueError` subclass), so that case moves to the invalid list. That degenerate "gate only" layout is the one that produced garbage in the bring-up trail (agent D 1.8), so the Dec behaviour is the right one. The `monkeypatch current_platform.device_count` (L21) is unnecessary for `ParallelConfig` alone |
| `::test_invalid_split` (L34-54) | enable without sizes, sizes without enable, zero / negative sizes, sum mismatch (2+3, 1+1 at TP 4) | same rules in `parallel.py:448-470`; Dec adds `sg_rotate_roles` without `enable_sg_parallel` -> error (L452-453) | ports with renames; one new case to add for the rotation flag |
| `::test_cli_arguments` (L57-76) | `--enable-mamba-sg-tp --tensor-parallel-size-gate 2 --tensor-parallel-size-ssm 2` parse into `EngineArgs` | `--enable-sg-parallel --tensor-parallel-gate-size 2 --tensor-parallel-ssm-size 2 [--sg-rotate-roles]` (`arg_utils.py:1018-1030`) | ports with renames |

Dec checks with **no** unit test at all: the architecture / `model_impl` / divisibility rule (`model.py:1222-1249`,
needs a `ModelConfig` with an `hf_config`, e.g. a tiny `MambaConfig`), the LoRA / speculative / v2-runner exclusion
(`vllm.py:934-943`), the TP > 2 condition for branch groups, and any CLI parsing. The Nov 22 config tests are the
cheapest way to close that gap; everything else in Nov 22 is either superseded or tests removed code.

---

## 7. Readiness blockers, ranked

Ranked by how much they stand between us and a trustworthy correctness-plus-benchmark run of his code in `mmp-sg`.

1. **Prefix caching parity is unresolved and the benchmark default is unverified.** With prefix caching on, TP vs
   both split layouts differ by 5.4e-4 to 8.9e-4 in fp32 on the 118-token fixture prompt and a plain TP-3 rerun by
   1.3e-4 (`sg-rotation-validation.json`, agent D 1.5), all above the 1e-4 the committed tests assert; the tests avoid
   it (`tests/v1/e2e/general/test_mamba_sg_parallel.py:133, 231`), the harness enables it (`harness/run.py:59`), the Dec 6
   server had it off. Nothing in the protocol (`docs/sg_one_collective_design.md` section 8) fixes the setting, and the
   effective default for `MambaForCausalLM` on 3034c8d38 was not determined here (open question 1). Mechanism is
   agent 3's slice (`vllm/v1/core/kv_cache_utils.py`, Mamba1 backend).
2. **Two of the four protocol cells cannot exist.** `vllm/config/model.py:1244-1249` requires `d_inner` divisible by both
   role sizes: 3+1 and 1+3 are rejected for Mamba-2.8B (5120) and Falcon-Mamba-7B (8192). Only 2+2 (fixed, rotated)
   at TP 4 and 1+1 at TP 2 are possible; the protocol table must be redrawn before any server is started.
3. **His manual validation cannot be reproduced from the copies.** `harness/run.py:64` imports the missing
   `fixed_continuation:FixedContinuation`; `run.py:11, 22` hard-code the snapshot and tokenise with the constant rather
   than `--model`; `run.py:70` encodes fixed roles (rotated runs fail the layout assert); `compare.py:63` writes to
   `/mnt/data`; the producers of the fp32 / asymmetric / rotation / EP JSONs are absent (agent D open question 4).
   Substitute for the processor in 2.2.
4. **GPU availability.** The 2- and 4-GPU tests skip silently when fewer devices are visible (`tests/utils.py:1999-2006`)
   and need about 20 percent free memory per visible GPU (`gpu_memory_utilization=0.2`); the harness needs all four
   A6000s at 84 percent (`run.py:54`); the idle server in `vllm-mamba-sg` has to be stopped first
   (`docs/e2_sg_closeout.md:40-41`). A skipped test looks like a pass in a terse summary.
5. **First build of the new base.** Network for the vllm-flash-attn tag (`cmake/external_projects/vllm_flash_attn.cmake:42`)
   and cargo crates; 20-30 min (inference); `SETUPTOOLS_SCM_PRETEND_VERSION=0.24.0` (`docker/sg/Dockerfile:44`,
   `docker/sg/build_vllm.sh:18`) labels the build as v0.24.0, so every log and `system_fingerprint` will misreport the
   code version unless it is changed for this checkout.
6. **`scripts/sg/smoke_sg.py` is incompatible and its pass criterion is vacuous for his design** (`smoke_sg.py:36`
   flag; `smoke_sg.py:62-65` criterion; the correct invariant in 4.4, from `kv_cache_utils.py:1361-1367, 1807-1824,
   2172-2185` and `gpu_model_runner.py:7086-7109`). Until rewritten, it cannot serve as the regression gate
   `docs/dev_workflow.md:14-15, 27` prescribes.
7. **Graph mode and warmup under SG.** `gpu_model_runner.py:7037-7040` pins `UNIFORM_BATCH` on all ranks and
   `kernel_warmup.py:136-140` skips the attention warmup forward whenever SG is on, so first-request latency includes
   JIT and piecewise execution covers every mixed batch; no graph-mode correctness evidence exists for the real
   checkpoints beyond bf16 Mamba 1+1 (`mamba-sg-validation.json`) and none for performance (agent D section 3).
8. **Coverage gaps that a benchmark would silently cross** (section 3): bf16 has no pass criterion; rotation has no
   real-checkpoint or bf16 accuracy run; nothing above 4 resident sequences with outputs checked; nothing beyond 8
   generated tokens; Falcon-Mamba never run; `async_scheduling` left at default only in the Mamba fixture test.
9. **AIPerf version split.** Host has 0.11.0 (`docs/NOTES.md:274`), his scripts require `aiperf>=0.14,<0.15`
   (`launch/jamba-sg-tp-speedbench.experiment.sh:38-41`) and download SPEED-Bench from HF; option aliases and dataset
   flags differ (5.3). Mixing versions across TP baseline and split cells, or against the Aug campaign, breaks
   comparability; the launcher must also record the server configuration, which AIPerf does not.
10. **RPC plumbing for the rank check.** Function-based `collective_rpc` needs `VLLM_ALLOW_INSECURE_SERIALIZATION=1`
    (`vllm/v1/serial_utils.py:214-224`); a `worker_extension_cls` needs the module importable in forked workers
    (`vllm/v1/worker/worker_base.py:261-275`), i.e. `/workspace/scripts/sg` on `PYTHONPATH` or the script run from that
    directory as his harness does.
11. Resolved, not a blocker: the `_moe_C` schema is identical in base, branch and our fork
    (`csrc/libtorch_stable/moe/torch_bindings.cpp:8-11`), so `jamba_moe_compat` must not be installed (2.4).
12. Resolved, not a blocker: `tests/utils.py:28 import anthropic` is satisfied by `requirements/common.txt:51` in both
    bases (inference: the base image installs common.txt; a one-line import check confirms it).

---

## Open questions

1. What is vLLM's effective prefix-caching default for `MambaForCausalLM` and `JambaForCausalLM` on 3034c8d38 when
   `--enable-prefix-caching` is not given (the harness logs show the "Mamba cache mode is set to 'all'" warning only
   because the harness enabled it)? This decides whether blocker 1 is on the benchmark path at all.
2. Why `async_scheduling=False` in the Jamba e2e test (`test_mamba_sg_parallel.py:230`) and the harness (`run.py:58`)
   but not in the Mamba e2e test? Determinism of admission for logit comparison (inference), or an interaction with
   `worker_extension_cls` / `logits_processors` / the SG exchange that we have not seen?
3. Where are `fixed_continuation.py` and the producer scripts of the five JSON validations (handover section 8,
   question 6)? Without them the fp32 real-checkpoint evidence can be re-derived only by rewriting the harness.
4. Was the Dec 11 `spec_bench` sweep (`--concurrency 1,...,512`, `--osl 512`) ever run, and did the server have
   `--max-num-seqs 512`? It is the only script shaped like a split-vs-TP comparison, and `~/jamba-sg-tp/` has no
   artifacts (agent D section 4).
5. Which exact AIPerf behaviours differ between 0.11.0 and 0.14.0 for our flags (comma-list sweeps, `max_tokens` vs
   `max_completion_tokens` in the payload, default run length)? Verified here only against the current reference and
   his recorded 0.14.0 command; `aiperf profile --help` on both installs settles it.
6. Did any run combine `--sg-rotate-roles` with CUDA graphs on a real checkpoint, or with bf16? None is in the copies.
7. Does the `vllm/vllm-openai:v0.24.0` base image actually ship `anthropic` (so that `tests/utils.py` imports in
   `mmp-sg`), and which `transformers` version does it carry (both bases require `>= 5.5.3`; the test lock moved to
   5.13.1)?
