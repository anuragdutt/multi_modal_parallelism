# Hazem's SSM/gate split in vLLM: handover record

Started 2026-12-15. Provenance tags: [guppy] = observed on the machine, [git] = read from the branches,
[agent-X] = from the subagent report named in section 5, (inference) = our reading.
Status: inventory, preservation and code analysis complete (2026-12-15); benchmark of his design not yet run.

## 0. TL;DR

- His current implementation is `hazem/switch-ssm-gate` (Dec 1): gate ranks hold the z-half of `in_proj` and an
  `out_proj` shard; SSM ranks hold the x-half, conv, `x_proj`, `dt_proj`, the scan and the state, and an `out_proj`
  shard; one TP-wide all-to-all swaps `silu(z)` and the ungated scan output per channel shard; both roles multiply
  and reduce `out_proj` inside their own role group. Mamba, Falcon-Mamba and Jamba; optional per-layer role rotation.
- It is correct: fp32 logits match TP to about 1e-6 RMSE on real Mamba-2.8B (1+1, 1+2, 2+1, 2+2) and Jamba-v0.1 (1+1,
  2+2); bf16 within baseline noise; the committed GPU tests include the chunked-prefill scenario that broke the July
  code. The one open correctness item is a prefix-caching-on discrepancy of about 5e-4 to 9e-4 in fp32.
- It has never been benchmarked against TP. The only AIPerf run is a four-day run at 2.3 tokens/s; its `/metrics`
  block size (160) shows it was served by the split with SSM role size 2 (second pass, agent 4), dtype still unknown.
- Second-pass finding: the split halves Jamba's cache capacity at equal memory budget (the SSM rank's Mamba page pads
  the attention page from 80 to 160 tokens); rotation cannot recover it. Details in `docs/hazem_code_map.md` 1.7.
- Modelled from our measured primitives, his 2+2 beats TP-4 by 13-22 percent at batch 32-256 under the default NCCL
  transport and loses by 23-40 percent once P2P is enabled; 1+1 loses to TP-2 everywhere. The decisive experiment is
  his 2+2 vs TP-4 under both transports.
- The three earlier lineages are superseded: the kernel branches split the stock prefill scan into ungated scan plus
  SiLU (no new math, compiled in his container but never called), the all-to-all commit on the July code is broken
  work-in-progress, and the Nov 22 log-domain-product design costs four collectives per block with eight times the
  bytes.
- Everything is preserved: branches mirrored in your fork as `hazem/*`, a verified 17.7 GB archive of `/vllm`, his
  results and harness in your home, small copies in `handover/hazem/`. Jamba-v0.1 weights must be re-downloaded.

## 1. Where the work is (and is not) [guppy]

| item | location | state on 2026-12-15 |
|---|---|---|
| account | `hmasarani`, uid 3911, group fsl, home `/home/hmasarani` (world-readable) | last logins Dec 6, 7, 11, 13, 14; idle screen session `mamba-parallel` |
| **code, latest** | container `vllm-mamba-sg` (id `db558a35677a`, created 2026-07-21 from vllm/vllm-openai v0.24.0 `4091d5593f77`), path `/vllm` | git checkout, branch `switch-ssm-gate` @ 55ce7fb (Dec 1), clean, identical to GitHub; built from source (`/vllm/build`, `/vllm/.deps`); custom kernels `gate_path_fwd`/`ssm_path_fwd` compiled into `/vllm/vllm/_C_stable_libtorch.abi3.so` (built Nov 9) |
| **runtime** | `/vllm/.venv/bin/python` | editable install `vllm 0.1.dev18776+g3034c8d38` pointing at `/vllm/vllm`. The system Python of the container still has v0.24.0 with the July 31 SG files: it is NOT his current code |
| results | container `/mnt/data/*.json`, `/tmp/jamba-sg-validation/` | Nov 22 - Dec 6; only in the container's writable layer (no bind mount) |
| launch scripts, benchmark | `~hmasarani/jamba-sg-tp/experiment.sh` (Dec 12), `~hmasarani/jamba-sg-tp-speedbench/` (Dec 6, one AIPerf run) | AIPerf, spec_bench / SPEED-Bench, OSL 512 |
| older prototypes | `~hmasarani/masarani/` (repos mamba-sg-tp, mamba-ssm-gate, falcon-mamba-ssm-gate, mamba-tp, mamba2-tp, model-distribution, HydraMamba, vllm@main) | no commit after July 2026; small uncommitted diffs (saved as patches) |
| GitHub | `hazemmasarani/vllm`: six branches, Oct 30 - Dec 1 | all commits authored as "Anurag Dutt <anurag2709@gmail.com>", several "Assisted-by: OpenAI Codex" |

Not where we first looked: his home directory holds no vLLM code; root was never needed (docker group + world-readable home).

## 2. Preservation done [guppy]

- Fork `anuragdutt/vllm` now carries mirrors `hazem/bcast-impl`, `hazem/a2a-single`, `hazem/prefill-split-cuda`,
  `hazem/ssm-gate-split`, `hazem/ssm-gate-split-2`, `hazem/switch-ssm-gate`, and the base `hazem/main-3034c8d`.
- Archive `/home/adutt/hazem-handover/vllm-mamba-sg_db558a35677a_20261215.tar` (17.7 GB): `/vllm` with venv, deps,
  build and compiled extensions; `/mnt/data`; `/tmp/jamba-sg-validation`. `MANIFEST.txt` beside it. `home/` holds the
  launch scripts, the AIPerf artifacts and `masarani-uncommitted/*.patch`.
- Small copies in this repo: `handover/hazem/` (see its README).
- The container itself was left running and untouched apart from the cache deletion in section 4.

## 3. Branch inventory [git]

Base for every branch: upstream vLLM `3034c8d38` (2026-07-15, about two weeks after v0.24.0).

| branch | head | date | commits | files / +lines / -lines | what (one line) |
|---|---|---|---|---|---|
| `bcast-impl` | e28a6a2 | Oct 30 | 3 (Aug 9 "mamba ssm-Gate TP", Aug 27 "falcon-Jamba", Oct 30 "use all-to-all for gate exchange") | 11 / 1119 / 16 | the July design committed, plus Jamba/Falcon wiring and an all-to-all gate exchange |
| `a2a-single` | f1ee21c | Oct 30 | 1 | 10 / 1112 / 74 | CUDA: selective scan split into `selective_scan_gate_fwd` / `selective_scan_ssm_fwd` |
| `prefill-split-cuda` | 58a0eeb | Nov 8 | 4 (= bcast-impl + "split cuda kernal") | 19 / 2411 / 16 | CUDA: `gate_path_fwd.cu`, `ssm_path_fwd.cu` (+ headers, bindings, tests); this is what is compiled in the container |
| `ssm-gate-split` | 5ff671d | Nov 22 | 1 | 14 / 1415 / 60 | separate TP groups for gate and SSM; "signed log-domain products aligned by channel"; Mamba only |
| `ssm-gate-split-2` | b84a237 | Nov 30 | 1 | 17 / 939 / 124 | rewrite: `mamba_sg.py`, modified stock `mamba_mixer.py`, Mamba + Jamba, e2e test |
| `switch-ssm-gate` | 55ce7fb | Dec 1 | 2 (= split-2 + rotation) | 17 / 1083 / 127 | adds rotation of gate/SSM roles across ranks; checked out in the container |

Three lineages, not one: (A) Aug-Nov 8 kernels on top of the July design; (B) Nov 22 separate-groups attempt;
(C) Nov 30-Dec 1 rewrite that the container runs.

## 4. Disk cleanup on guppy, 2026-12-15 [guppy]

Root disk 868 GB was 99% full (14 GB free); after cleanup 40% (494 GB free). Removed with the user's approval:
seven stopped orphan containers; images `vllm-mamba-sg:local`, `lm-mamba-sg:latest`, `vllm-mamba-sg-backup:2026-08-06`,
`vllm/vllm-openai:latest`, `local/vllm-engine`, `mmp:sg-replica`, the duplicate `mmp:stage1-2026-10-01` tag, and old
unrelated images (ml_tasks, pytorch x2, nvidia/cuda x2, carbon-tool set, mongo, influxdb, powerapi, ubuntu, test-clean,
hello-world); 13.7 GB dangling layers; 40 GB build cache; volume `vllm-sg-tp_hf-cache`; and all Hugging Face model caches
inside his container (`/tmp/huggingface*`, four more mamba-2.8b copies, 276 GB). Kept: the live container, `mmp:sg-src`,
`mmp:stage1`, the LLaDA/sglang pair, `vllm/vllm-openai:v0.30.0`, the `shared-data*` volumes.
Consequence: Jamba-v0.1 weights no longer exist on guppy (the user's NFS cache has only the metadata stub); re-download
about 97 GB into `/home/adutt/.cache/huggingface` when Jamba is run.

## 5. Code analysis

Full agent reports with file:line citations: `handover/hazem/analysis/`. This section keeps the mechanism and the
numbers; the reports keep the evidence.

### 5.B Lineage B: `ssm-gate-split` (5ff671d, Nov 22) [agent-B]

Status: a stand-alone attempt, superseded eight days later by lineage C; Mamba and Falcon-Mamba only (`jamba.py` untouched).

- **Flags.** `--enable-mamba-sg-tp --tensor-parallel-size-gate G --tensor-parallel-size-ssm S` with `G + S = TP`,
  `G >= 1`, `S >= 0` (`S = 0` is a "gate-only experiment" that silently turns the block into `out_proj(silu(in_proj_z(h)))`).
  Requires `--enforce-eager`, the V1 runner, no microbatching, no speculative decoding, and `d_inner` divisible by both
  `G` and `S`. Vocab padding becomes `lcm(64, TP)` so odd TP sizes (1+2, 3+2) work.
- **Roles.** Positional: TP ranks `[0, G)` are gate ranks, `[G, TP)` SSM ranks (gate first, as in July). One extra
  coordinator `mamba_branch_tp` holds the two sub-groups (plain NCCL, no device communicator). No pair group, no P2P.
- **Weights.** Nothing replicated across roles: gate ranks hold `[I/G, H]` of the z-half of `in_proj` and nothing else;
  SSM ranks hold `[I/S, H]` of the x-half, conv, `x_proj` (input-sharded, all-reduce over the S ranks), `dt_proj`,
  `A`, `D`, `out_proj` `[H, I/S]` (all-reduce over the S ranks) and the S-way sharded recurrent and conv state. The split
  happens once in `MambaForCausalLM.load_weights` by renumbering `in_proj` rows `[I, 2I)` to `[0, I)` for the gate side.
- **The join, the novel part.** The scan kernels run with `z=None` (ungated `y`). The product `y * silu(z)` is then formed
  through an all-reduce SUM over the **full TP group** of an fp32 workspace `[T, 2, I]`: every rank writes `log|v|` and
  `signbit(v)` of its own channel slice at its absolute channel offset (gate: `v = silu(z)`; SSM: `v = y`) and zeros
  elsewhere; each SSM rank reads back its slice, takes `exp`, negates where the sign count is exactly 1. Because every
  channel is owned by exactly one gate rank and one SSM rank, the SUM is the product, and `G != S` needs no gather or
  permutation. `log(0) = -inf` is handled; `-inf + inf` (an infinite factor against a zero) is not. Gate ranks discard the
  result.
- **Communication per block, decode step, SSM rank:** `x_proj` AR over S ranks, product AR over G+S ranks, `out_proj` AR
  over S ranks, broadcast of `[T, H]` from TP rank `G` to all TP ranks: four sequential steps (gate ranks: two). Mixed
  prefill+decode steps double the segment-dependent ones (six / three). Stock TP has two. The product AR carries
  `2 * I * 4` bytes per token on every rank (40 KB on Mamba-2.8B, 64 KB on Falcon-Mamba-7B) against `H * 2` bytes (5 KB /
  8 KB) for stock TP's `out_proj` reduction: about eight times the bytes, in fp32, shipping zeros for unowned channels.
  This is the zero-padded all-reduce our Nov 1 analysis rejected, made larger.
- **Reorder bug (our July F2) fixed here, independently of our 558de61 and differently:** `_may_reorder_batch` no longer
  returns early with zero cache groups, gate workers get `reorder_batch_threshold = 1` and build a tiny
  `MambaGateBatchMetadata(num_decode_tokens, num_prefill_tokens)` from the same CPU inputs and the same new
  `split_mamba_decodes_and_prefills` the Mamba1 backend uses. Gate workers own no cache groups; the scheduler is taught to
  take a cache-owning worker's KV config. No runtime cross-check that both roles agree on the shapes.
- **Plumbing.** `linear.py` gains a `tp_group` argument on the parallel linears, so the same classes shard and reduce over
  the branch group, using raw `torch.distributed` (bypassing vLLM's custom all-reduce). A per-step
  `torch.empty([T, 2, I], fp32)` workspace is allocated by the runner and passed through the forward context.
- **Tests.** CLI validation, role mapping with monkeypatched groups, a CPU emulation of the log/sign reduce (bit-exact bf16
  on eight channels incl. 0, -0.0, negatives, for (G,S) in {1+2, 2+2, 4+2, 2+4}), one KV-config test. No GPU, no
  end-to-end, no comparison against stock `MambaMixer`.
- **Reading (inference).** The purpose was to make `G != S` expressible with a single SUM collective and to fix F2. The
  cost is four communication steps per block and the largest cross-role payload of all lineages, which is consistent
  with it being abandoned for the rewrite.

### 5.A Lineage C, latest: `ssm-gate-split-2` -> `switch-ssm-gate` (Nov 30 - Dec 1) [agent-A]

Status: the design that runs in his container; Mamba, Falcon-Mamba and Jamba; GPU end-to-end tests against stock TP.
It is neither the July design nor our Nov 1 one-collective note.

- **Flags.** `--enable-sg-parallel --tensor-parallel-ssm-size N --tensor-parallel-gate-size M` (both required,
  `N + M = TP`, each `>= 1`) and `--sg-rotate-roles`. `intermediate_size` must be divisible by both `N` and `M`, so for
  `d_inner` 5120 / 8192 only 1+1, 2+2, 4+4 are accepted; 1+3 and 3+1 are rejected. Refused with LoRA, speculative
  decoding or the V2 runner, and for any model other than native Mamba / FalconMamba / Jamba.
- **Roles.** Positional, gate ranks first: TP ranks `[0, M)` gate, `[M, TP)` SSM. With `--sg-rotate-roles` the gate window
  shifts by one rank per Mamba mixer (rotation = mixer index; Mamba counts decoder layers, Jamba counts Mamba layers), and
  weights and recurrent state follow the per-layer role. One NCCL `mamba_branch` communicator per rotation (only when
  `TP > 2`, `use_device_communicator=False`, so raw `torch.distributed`); the cross-role exchange uses the stock TP
  device group.
- **Weights.** Gate rank: z-half of `in_proj` sharded `M` ways **and an `out_proj` shard** (`[H, I/M]`). SSM rank: x-half
  of `in_proj` sharded `N` ways, conv, `x_proj` (input-sharded, reduced inside the SSM group), `dt_proj`, `A`, `D`,
  `out_proj` shard `[H, I/N]`, recurrent and conv state sharded `N` ways. So each role group holds one full copy of
  `out_proj` across its ranks: `out_proj` is replicated across roles, sharded within a role. `MambaSGInputProjection`
  narrows the packed `[2I, H]` `in_proj` to the x- or z-half, and the stock parallel linears gain `tp_size` / `tp_rank`
  override kwargs so their loaders slice by role rank.
- **The join.** SSM ranks run the scan kernels with `z=None` (ungated `y`); gate ranks apply SiLU themselves. One
  `torch.distributed.all_to_all_single` over the **whole TP group** ships `silu(z)` gate->SSM and `y` SSM->gate in a single
  call (`mamba_sg.py:113-119`), each direction `[I/N, T_pad]`. **Both roles** then form `gated = send * recv` on their
  own channel shard, run their `out_proj` shard, and all-reduce the partial sums **inside their own role group**
  (`mamba_sg.py:120, 137`). The block output is therefore complete on every rank without a broadcast, because each role
  group sums over all channels on its own.
- **Communication per block.** SSM rank: one or two role-group all-reduces of the `x_proj` output (`[T_sub, dt_rank+2N]`,
  one per prefill/decode sub-batch), one TP-wide all-to-all, one role-group all-reduce of `out_proj` partials `[T_pad, H]`.
  Gate rank: the all-to-all and one role-group all-reduce. At 1+1 (TP 2) the role groups are single ranks, so it is
  **exactly one collective per block per rank**; at 2+2 the SSM ranks do three steps (two of them 2-rank), the gate
  ranks two. Stock TP-4 does two 4-rank all-reduces. Gate ranks run one GEMM plus SiLU and then wait in the all-to-all
  while SSM ranks run conv, `x_proj`, `dt_proj` and the scan.
- **Cache and batch reorder (our July F2).** Gate ranks remain spec-less and allocate no state. `kv_cache_utils.py` keeps
  empty groups with preserved indices, shares `num_blocks` from workers that have specs, and the scheduler unions layer
  names across workers (needed under rotation). `gpu_model_runner.py` appends the Mamba1 reorder threshold on every rank
  under SG and pins CUDA-graph support to `UNIFORM_BATCH`, so all ranks reorder and pad identically. Same bug class we
  fixed in 558de61, different fix (no dummy state buffer).
- **Classes.** The stock `MambaMixer` is made SG-aware through an `sg_exchange` kwarg; `MambaMixerSSM` is a five-line
  subclass; `MambaMixerGate` is a new `PluggableLayer` (not a `MambaBase`) holding the `in_proj` z-shard and the
  `out_proj` shard, dispatching through the same `torch.ops.vllm.mamba_mixer` custom op. `kernel_warmup.py` skips the
  FlashInfer mixed-batch warm-up forward under SG so gate ranks do not run a collective-bearing dummy forward alone.
- **Tests.** CPU: peer/shard map under rotation for (8,2), (3,1), (3,2); two `kv_cache_utils` tests for a cacheless gate
  worker. GPU (`tests/v1/e2e/general/test_mamba_sg_parallel.py`): tiny random-init Mamba at TP 2 (1+1) and Jamba at TP 4
  (2+2, fixed and rotated, asserting per-rank Mamba-layer ownership `[[2],[],[0],[0,2]]`), full-vocab fp32 logits versus
  stock TP with RMS delta `< 1e-4` and identical greedy tokens, chunked prefill with `max_num_batched_tokens=32` so a
  48-token prompt prefills while a 3-token prompt decodes (the F2 scenario), `enforce_eager=True`, multiprocessing
  backend. Run with plain `pytest <file>::<test>` on a 2- or 4-GPU box.
- **Not covered by any GPU test:** uneven role sizes (the fp32 `out_proj` path for them also bypasses the quant method),
  CUDA graphs, prefix caching, bf16/fp16, real model sizes, role sizes of three or more. Risk (inference): the two role
  groups each reduce `out_proj` with their own communicator and nothing re-synchronises the replicated residual stream
  across roles, so in low precision the gate side and the SSM side could drift apart over depth.
- **Cost shape (arithmetic).** Mamba-2.8B 2+2 bf16: each rank streams about 26-28 MB of mixer weights per layer against
  20.7 MB for a TP-4 rank; 1+1: about 54 MB against 41 MB for TP-2. Any win must come from the cheaper collectives,
  which the design does deliver (2-rank reductions plus one pairwise exchange instead of two 4-rank reductions).
  Section 6 puts our measured primitives on it.
- **Rotation purpose (inference):** balance SSM-side weight and state memory and compute across ranks over depth; it
  does not shorten the per-layer critical path.

### 5.C Lineage A, kernels: `bcast-impl`, `a2a-single`, `prefill-split-cuda` (Aug 9 - Nov 8) [agent-C]

Status: superseded. Nothing in these branches is a dependency of the latest design; the kernels compiled in his
container are dead code.

- **`2195e2a` (Aug 9) is the July snapshot.** Semantically identical to `vllm_overlays/sg-2026-07-31/` for the three SG
  files (ruff reflow, SPDX headers, three unused imports dropped). `mamba_mixer_ssm.py` then stays byte-identical through
  both branch tips. The snapshot's `mamba_mixer_ssm_old.py` has no git counterpart.
- **`4c0c736` (Aug 27, "falcon-Jamba")** touches `jamba.py`, not `mamba.py`: mixer chosen by role, role = first TP/2 ranks,
  weights of the other role skipped, state shape halved; `MambaMixerGate` becomes a `MambaBase` whose cache spec is `None`
  unless the model is Jamba. So on pure Mamba and Falcon-Mamba the gate ranks still own no cache groups: the July reorder
  bug (our F2, fixed in our 558de61) is present on `bcast-impl` and `prefill-split-cuda`. Falcon-Mamba needs no wiring
  beyond the registry alias to `MambaForCausalLM`.
- **`e28a6a2` (Oct 30, "use all-to-all for gate exchange")** changes only the gate side: `send(gate)` + `broadcast(output)`
  become one `pair_group.all_to_all_single(gate, output, ...)`, while the SSM mixer still does `recv` + `broadcast`. The
  collectives no longer match and the split sizes violate the `all_to_all_single` contract: as committed it cannot run
  (inference). It is the committed form of the inconsistent work-in-progress noted in NOTES.md 4.2; `4c0c736` is the last
  consistent send/broadcast commit. Also adds a 16-line generic `all_to_all_single` on the device communicator base.
- **`a2a-single` (Oct 30, one commit on main):** replaces the stock prefill scan op with two: `selective_scan_ssm_fwd`
  (stock `selective_scan_fwd.cu` with the `kHasZ` epilogue deleted, ungated `y` written in place) and
  `selective_scan_gate_fwd` (a 90-line in-place elementwise SiLU on `z`); the product moves to Python (`mul_`). It rewires
  the **stock TP** `MambaMixer` prefill path only; decode is unchanged; there is no role split on this branch. Functionally
  equal to the stock op with `z=None` followed by `F.silu`. Complete, tested (strided/in-place SiLU test; `has_z` added
  to the scan tests), but it removes `torch.ops._C.selective_scan_fwd`.
- **`prefill-split-cuda` (Nov 8, on `bcast-impl`):** adds `gate_path_fwd` / `ssm_path_fwd` beside the untouched stock op,
  with a self-contained header duplicating the helpers, torch bindings, one test against the fused stock kernel
  (batch 1, dim 4, dstate 8, seqlen up to 4096, no varlen, no prefix caching). **No Python wrapper and no caller:**
  `mamba_mixer_ssm.py` still calls the fused `selective_scan_fn(..., gate_p, ...)` and `selective_state_update(z=gate_d)`.
  This matches the container's `_C_stable_libtorch.abi3.so` (built Nov 9) exporting exactly these two unused symbols.
- **What the kernels do, in one line:** the same split of the stock prefill scan on both kernel branches: ungated SSM
  scan plus a separate SiLU, join in Python. No new math, no fusion, no decode kernel, no state-handling change. The
  only numerical difference from stock is that `y` and `silu(z)` are each rounded to the activation dtype before the
  product (the fused epilogue multiplies once in fp32); the bf16 test tolerances absorb it.
- **Relation to the latest design:** `switch-ssm-gate` references none of these ops (grep empty, no csrc / CMake /
  `_custom_ops` changes). It uses the stock scan with `gate_p=None`, `F.silu` on gate ranks, and a single
  `torch.distributed.all_to_all_single` over the full TP group exchanging equal-shaped channel slices
  (`mamba_sg.py:113-120`), and it fixes the reorder bug by appending the Mamba1 reorder threshold on every rank in the
  model runner (no dummy state buffer, unlike our 558de61). Details in 5.A.
- **Loose ends found:** dead helpers in `bcast-impl` (`is_gate_model_rank`, `get_gate_model_parallel_rank`, ...), a
  commented-out `use_gate_path` parameter, equal-role-size-only validation and a duplicated even-TP check; no TODO or
  FIXME anywhere.

### 5.D Validation evidence and benchmark artifacts [agent-D]

What exists: six result JSONs (Nov 29 x4, Nov 30, Dec 6) and a Nov 21-22 bring-up directory with logits dumps;
a four-run Jamba harness (Nov 29); one completed AIPerf run (Dec 6-10); two launch scripts; four prototype patches.
Copies: `handover/hazem/{validation,harness,launch,aiperf,prototype_patches}`.

- **Mamba-2.8B correctness: validated, decisively in fp32.** Split vs TP logits RMSE 3.9e-6 to 6.8e-6 (relative about
  3e-7) for layouts 1+1, 1+2, 2+1, 2+2 against TP 1/2/4 (`fp32-mamba-jamba-tp-rmse.json`, `mamba-asymmetric-split-rmse.json`).
  bf16: RMSE 0.09-0.13 (relative 0.4-0.6 percent), 17-18 of 18 greedy tokens equal; the 1+1 split under CUDA graphs is
  as close as eager (`mamba-sg-validation.json`).
- **Jamba-v0.1: validated in fp32** (1+1 and 2+2 vs TP 1/2/4: 5.8e-6 to 8.0e-6). bf16 inconclusive on its own: split 2+2
  vs TP-4 relative RMSE 6.5-10.8 percent, but the TP-4 baseline's warm-vs-cold (prefix cache) self-difference is
  3.0-10.1 percent, so bf16 noise dominates; top-1 agreement equals the baseline's self-agreement. 1+2 / 2+1 are
  impossible on Jamba-v0.1 (32 heads) and were covered only by a random 12-head fixture.
- **Rotation:** parity validated on random fixtures only, fp32 (fixed vs rotated 2-3e-7 on Mamba, 2.3e-5 on Jamba under
  CUDA graphs), with one outlier: the 1+2 Mamba fixture with prefix caching on (8.9e-4). Capacity on real checkpoints
  (fp32, TP 4, 2+2, 256 MiB KV per rank): Mamba-2.8B no-preemption concurrency 20 -> 42 with rotation; Jamba unchanged
  at 25. No rotation accuracy check on a real checkpoint, none in bf16.
- **Unexplained:** with prefix caching ON, TP differs from both split layouts by RMSE 5.4e-4 to 8.9e-4 in fp32 on the
  118-token fixture prompt (3.4e-7 with it OFF), and two plain TP-3 runs differed by 1.3e-4 when the scheduler chunked
  differently. Both exceed the 1e-4 threshold the committed e2e test asserts; the committed test runs with prefix
  caching off.
- **Expert parallelism (Dec 6):** EP 4 on Jamba fp32 2+2 changes neither cache blocks nor concurrency, fixed or rotated.
  Null result.
- **The Jamba harness** (`run.py`, `compare.py`): `LLM(Jamba-v0.1, bf16, TP 4, mp, eager or CUDA-graph sizes [1,2,4],
  prefix caching on, chunked prefill 512, max_num_seqs 4)` with and without `enable_sg_parallel` 2+2, cold and warm
  passes over prompts of 5 / 6 / 2208 tokens with forced 6-token continuations, per-rank cache layout asserted (gate
  ranks 4 attention / 0 Mamba specs, SSM ranks 4 / 28), full-vocab logits saved; `compare.py` reports RMSE, relative,
  max-abs and top-1 with no pass/fail threshold. All four logs completed cleanly; split ranks hold 1.5-2.1 percent more
  weight bytes and 4-5 percent less KV. `jamba_moe_compat` is a `vllm.general_plugins` entry point wrapping
  `topk_softmax` for the 7-argument compiled `_moe_C` schema (the plugin form of the Aug 27 source shim); the backed-up
  `moe-original.abi3.so` is presumably the swapped original extension (inference). The `fixed_continuation` logits
  processor the harness imports is in neither the copy nor the branch.
- **The AIPerf run** (aiperf 0.14.0, Jamba-v0.1, completions, streaming, SPEED-Bench throughput_1k, 1536 prompts of
  mean ISL 1208, concurrency 4, max_tokens 512, no ignore_eos): all requests succeeded, output throughput 2.30 tokens/s,
  ITL 1.72 s per token with 17 ms jitter, TTFT 9.2 s, duration 3.94 days. Nothing in the artifact records TP size, SG
  flags, dtype or GPU. The server decoded a 4-sequence batch at 1.7 s per step for four days; consistent (inference) with
  an fp32 CPU-offload configuration like his fp32 capacity runs earlier that day, not with a bf16 TP-4 server (the
  August campaign's ITL was 42-47 ms). **As split-vs-TP performance evidence it is unusable:** one unlabelled
  configuration. The sibling artifact directory is empty, so there was only this run; the spec_bench sweep script
  (Dec 11, concurrency 1 to 512, OSL 512) has no artifacts.
- **Prototype patches:** debug prints, timings, an fp16-communication fix for the discarded-reduce bug our NOTES.md F6
  flagged; nothing newer than 2025-10 and nothing touching vLLM.
- **Bring-up trail (Nov 21-22):** first 1+1 split produced garbage (RMSE 26), fixed by the exchange; afterwards 1+1 / 1+2
  / 2+2 matched TP in bf16 with equal argmax in prefill, decode and mixed phases.
- **Gaps:** no Falcon-Mamba validation anywhere; no rotation accuracy on real checkpoints or in bf16; **no split-vs-TP
  performance comparison of the Dec implementation at all**; every accuracy run used `max_num_seqs <= 4`; the
  prefix-caching discrepancy is unexplained; the producer scripts of the fp32 / asymmetric / rotation / EP JSONs are not
  in the copies.


## 6. Comparison with our fork and what the numbers say

**Against our `mmp/sg`.** Ours is the July design (gate ranks send `z` to a paired SSM rank; SSM ranks do everything
with two 2-rank all-reduces and a broadcast) plus our 558de61 fix. His Dec design supersedes it on every axis: a
single exchange instead of send plus broadcast, `out_proj` on both roles so no broadcast is needed, stock parallel
linears instead of hand-rolled layers, arbitrary (divisible) role sizes, per-layer rotation, a different fix of the
same reorder bug, Jamba support, and GPU end-to-end tests against TP. Nothing in our branch is worth keeping except the
history; the overlay in `vllm_overlays/sg-2026-07-31/` remains the record of the July state.

**Against our Nov 1 one-collective note.** Different trade. Our note replicated the x-side and the whole `out_proj` to
reach one collective at any role size and lost 1.5-2.6x to TP-4 in the measured model. His design keeps `x_proj`
sharded (one small reduction inside the SSM group), replicates `out_proj` only across roles (each rank streams about
26-28 MB per layer at 2+2 on Mamba-2.8B against 20.7 MB for TP-4), and replaces TP's two 4-rank all-reduces with
two 2-rank all-reduces and one pairwise exchange. It is one collective per block only at 1+1.

**Modelled performance of his layout, from our measured primitives** (`scripts/sg/model_hazem_layout.py`, decode,
per layer, slowest role plus its collectives; the all-to-all is approximated by the measured pairwise send of an
`[I/2, T]` slice; this is a model, not a measurement of his code):

| NCCL | model | B | TP-4 us | Hazem 2+2 us | ratio | TP-2 us | Hazem 1+1 us | ratio |
|---|---|---|---|---|---|---|---|---|
| default | mamba-2.8b | 1 | 81 | 91 | 1.12 | 103 | 131 | 1.28 |
| default | mamba-2.8b | 8 | 92 | 103 | 1.12 | 109 | 148 | 1.36 |
| default | mamba-2.8b | 32 | 148 | 128 | 0.87 | 132 | 198 | 1.50 |
| default | mamba-2.8b | 128 | 324 | 286 | 0.88 | 259 | 381 | 1.47 |
| default | mamba-2.8b | 256 | 574 | 464 | 0.81 | 430 | 671 | 1.56 |
| default | falcon-mamba-7b | 1 | 130 | 157 | 1.20 | 204 | 267 | 1.31 |
| default | falcon-mamba-7b | 8 | 161 | 178 | 1.11 | 219 | 291 | 1.33 |
| default | falcon-mamba-7b | 32 | 250 | 237 | 0.95 | 276 | 381 | 1.38 |
| default | falcon-mamba-7b | 128 | 503 | 432 | 0.86 | 447 | 691 | 1.55 |
| default | falcon-mamba-7b | 256 | 1022 | 793 | 0.78 | 782 | 1280 | 1.64 |
| p2psys | mamba-2.8b | 1 | 70 | 91 | 1.30 | 103 | 132 | 1.28 |
| p2psys | mamba-2.8b | 8 | 78 | 103 | 1.32 | 109 | 149 | 1.37 |
| p2psys | mamba-2.8b | 32 | 104 | 130 | 1.25 | 133 | 199 | 1.49 |
| p2psys | mamba-2.8b | 128 | 233 | 287 | 1.23 | 259 | 381 | 1.47 |
| p2psys | mamba-2.8b | 256 | 341 | 464 | 1.36 | 429 | 674 | 1.57 |
| p2psys | falcon-mamba-7b | 1 | 124 | 157 | 1.26 | 204 | 268 | 1.32 |
| p2psys | falcon-mamba-7b | 8 | 141 | 177 | 1.26 | 219 | 291 | 1.33 |
| p2psys | falcon-mamba-7b | 32 | 179 | 238 | 1.33 | 278 | 384 | 1.38 |
| p2psys | falcon-mamba-7b | 128 | 334 | 432 | 1.29 | 448 | 690 | 1.54 |
| p2psys | falcon-mamba-7b | 256 | 569 | 800 | 1.40 | 789 | 1283 | 1.63 |

Reading: under the NCCL defaults that `vllm serve` uses today, his 2+2 is 12-20 percent slower than TP-4 at batch 1-8
and 13-22 percent faster at batch 32-256 on both models, because 2-rank reductions and a pairwise exchange are far
cheaper than 4-rank reductions on guppy's all-PCIe topology (section 9.3 of `sg_one_collective_design.md`). With
`NCCL_P2P_LEVEL=SYS`, which makes the 4-rank collectives 1.5-3.6x faster, the same layout is 23-40 percent slower than
TP-4 everywhere. His 1+1 is 1.3-1.6x slower than TP-2 under either transport (full x-side, full scan and full
`out_proj` on one rank). Conclusion (model): the Dec design's advantage is real but it is an artefact of the default
transport, not of the split; the decisive experiment is his 2+2 against TP-4 under both transports, which no one has
run.

**Recommendation.**
1. Adopt `hazem/switch-ssm-gate` (mirrored as `origin/hazem/switch-ssm-gate`) as the SG implementation going forward;
   retire `mmp/sg` to history.
2. Run the server/client campaign on it, not on the July code: Mamba-2.8B then Falcon-Mamba-7B, TP-4 stock vs 2+2
   fixed vs 2+2 rotated, NCCL defaults and `NCCL_P2P_LEVEL=SYS`, AIPerf SPEED-Bench throughput_1k, OSL 128 with
   ignore_eos, CUDA graphs where the runner allows (`UNIFORM_BATCH` pinned under SG). That replaces E2 part 2.
3. Before trusting bf16 numbers, settle the prefix-caching discrepancy (5.D) and run the committed e2e test with
   prefix caching on; and check the cross-role residual drift risk (5.A) with a long bf16 generation.
4. Jamba needs the 97 GB weights re-downloaded into your NFS cache first.


## 7. How to run his code

In his container (fastest, his exact environment; leaves the container unchanged apart from caches):

```
docker exec -it db558a35677a bash
export HF_HOME=/root/.cache/huggingface        # the bind mount of adutt's NFS cache; mamba-2.8b and falcon-mamba-7b are there
/vllm/.venv/bin/python -m pytest /vllm/tests/v1/e2e/general/test_mamba_sg_parallel.py -x -q     # 2 or 4 GPUs
/vllm/.venv/bin/vllm serve state-spaces/mamba-2.8b-hf --tensor-parallel-size 4 \
    --enable-sg-parallel --tensor-parallel-ssm-size 2 --tensor-parallel-gate-size 2 [--sg-rotate-roles] \
    --max-model-len 4096 --dtype bfloat16
```
`/vllm/.venv/bin/vllm` imports `/vllm/vllm` (editable). Role sizes must divide `d_inner` (5120 / 8192): 2+2 at TP 4,
1+1 at TP 2. `--enforce-eager` is what his tests used; the runner pins CUDA-graph support to uniform batches under SG.

In our container (`mmp-sg`, editable build from `vllm_fork`): check out `hazem/switch-ssm-gate` in `vllm_fork`
(base 3034c8d38, two weeks after our v0.24.0 base), rebuild with `docker/sg/build_vllm.sh` (about 20 minutes; the
branch adds no kernels, so a stock build of that base is enough), then the same commands with the system Python.

Client: his `handover/hazem/launch/jamba-sg-tp-speedbench.experiment.sh` is AIPerf against port 8000 with SPEED-Bench;
our protocol in `docs/sg_one_collective_design.md` section 8 adds `--osl 128`, `ignore_eos:true` and the concurrency
sweep.

## 8. Questions for Hazem

1. Was any split-vs-TP performance comparison of the Dec implementation ever run, and what server configuration
   produced the Dec 6 AIPerf run (2.3 tokens/s, 1.7 s per step: fp32? CPU offload?).
2. The prefix-caching-on discrepancy (RMSE 5e-4 to 9e-4 in fp32 between TP and both split layouts, and between two TP-3
   runs with different chunking): known cause?
3. Why raw `torch.distributed` with `use_device_communicator=False` for the SG groups: a CUDA-graph capture problem with
   the pynccl path, or expedience?
4. Was rotation ever validated on a real checkpoint, or in bf16? Any observed drift between the gate-side and
   SSM-side residual streams over long generations?
5. Uneven role sizes (1+3, 3+1): is a padded-shard path planned, or is divisibility a deliberate limit?
6. Where are the producer scripts for the fp32 / asymmetric / rotation / expert-parallel JSONs and the
   `fixed_continuation` logits processor? They are not in the container copies or the branch.
7. Were the `prefill-split-cuda` kernels meant to be wired into the mixers (they are compiled but uncalled), and is the
   `a2a-single` replacement of the stock scan op intended for anything?
8. The commits on all six branches carry Anurag's name and email as author and signer. Intended?
9. Is `moe-original.abi3.so` the swapped original `_moe_C`, and is the `jamba_moe_compat` plugin still required on the
   3034c8d38 base?
10. The empty Dec 6 artifact directory and the Dec 11 spec_bench script: were those runs started?

## 9. Provenance

Inspection commands were read-only (`ls`, `find`, `git --no-optional-locks`, `docker exec` listings, `docker inspect`).
Cleanup commands are listed in section 4. Agent reports are kept with the job's working files and summarized here.
