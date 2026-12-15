# Hazem's SSM/gate split in vLLM: handover record

Started 2026-12-15. Provenance tags: [guppy] = observed on the machine, [git] = read from the branches,
[agent-X] = from the subagent report named in section 5, (inference) = our reading.
Status: inventory and preservation complete; code analysis in progress (section 5 onward fills from the agent reports).

## 0. TL;DR

Pending the analysis sections.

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

Pending.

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

Pending.

## 6. Comparison with our fork (`mmp/sg`) and recommendation

Pending.

## 7. How to run his code

Pending (container venv, flags, e2e test, AIPerf scripts).

## 8. Questions for Hazem

Pending.

## 9. Provenance

Inspection commands were read-only (`ls`, `find`, `git --no-optional-locks`, `docker exec` listings, `docker inspect`).
Cleanup commands are listed in section 4. Agent reports are kept with the job's working files and summarized here.
