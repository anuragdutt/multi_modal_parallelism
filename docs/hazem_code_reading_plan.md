# Reading plan: Hazem's SSM/gate split in vLLM, second pass (2026-12-15)

Purpose: understand the full code change on `hazem/switch-ssm-gate` (base upstream `3034c8d38`) deeply enough to
decide what we keep, what we change and what our contribution is; in particular, to map every place where the code
decides what to shard and what to replicate. First-pass reports: `handover/hazem/analysis/agent_{A,B,C,D}_*.md`.
Scope decision: understanding only; no experiment list is drafted in this phase. GDN gets a full agent.

## Step 0

Read-only worktrees on etracker1 from the mirrored branches: `/tmp/pace-vllm-hazem` (= `hazem/switch-ssm-gate`,
detached) and `/tmp/pace-vllm-base` (= upstream `3034c8d38`). Agents grep and read whole files there; nothing on
guppy is touched in this phase.

## Agents (parallel, one vertical slice each)

| # | slice | files (his branch, plus the stock code they hook into) | deliverable |
|---|---|---|---|
| 1 | configuration and process groups | `engine/arg_utils.py`, `config/{parallel,model,vllm}.py`, `distributed/parallel_state.py`, GroupCoordinator, graph-capture plumbing | constraint list (divisibility, equal-size exchange, eager-only paths, raw `torch.distributed`), role/rotation assignment, what uneven roles and other rotation schedules need; decision points |
| 2 | mixer dataflow | `layers/mamba/{mamba_sg,mamba_mixer,mamba_mixer_gate,mamba_mixer_ssm}.py`, `layers/linear.py` overrides, `models/mamba.py` loading, scan ops | tensor-shape walkthroughs (prefill, decode, mixed; 2+2, 1+1; what breaks at 3+1); catalogue of decision points: per weight, where its partition is chosen, by what rule, what changing it touches |
| 3 | scheduler, runner, cache | `v1/core/kv_cache_utils.py`, `v1/worker/gpu_model_runner.py`, `warmup/kernel_warmup.py`, Mamba1 backend, scheduler cache config | how lockstep is guaranteed, what blocks full CUDA graphs, prefix-caching discrepancy hypothesis, rotation requirements |
| 4 | Jamba and the road to GDN | `models/jamba.py`, stock Jamba attention/MoE, `jamba_moe_compat`; stock `mamba_mixer2.py`, `Mixer2RMSNormGated`, GatedDeltaNet / Qwen3-Next, Nemotron-H | the same decision points in Mamba-2 and GDN mixers; extra collectives (gated norm), head-based sharding units; feasibility map |
| 5 | tests, harness, benchmark readiness | `tests/v1/e2e/general/test_mamba_sg_parallel.py`, `tests/v1/core/test_kv_cache_utils.py`, `handover/hazem/harness/*`, Nov 22 tests worth porting, `requirements/`, our `docker/sg/*` | coverage map; correctness-suite needs (bf16, graphs, prefix caching, real checkpoints, concurrency, drift); how the branch goes into `vllm_fork` and `mmp-sg` |
| 6 | performance anatomy | same mixer files as 2, plus the custom-op dispatch and runner padding | per block and per role: kernels, elementwise extras, collectives with group and bytes, graph status; op list for `scripts/sg/model_hazem_layout.py`; cheapest speed-ups visible |

Common rules for every agent: read-only (no edits, no checkout, no fetch); cite `file:line` in the worktree; mark
inferences; separate "what it does" from "what it is for"; record decision points in one format:
`DP-n | what is decided | where | rule or constraint | alternatives | cost terms (weight bytes per rank, collective
bytes and group size, state) | what changing it touches`.

## Synthesis (after the agents)

- `docs/hazem_code_map.md`: component map with invariants, decision points and extension hooks.
- `docs/sg_keep_change_contribute.md`: the keep / change / contribute matrix for discussion (no experiment list yet).
- `scripts/sg/model_hazem_layout.py` updated with the exact op list.
