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

Filled from the agent reports (A: `switch-ssm-gate`; B: `ssm-gate-split`; C: kernels and `bcast-impl`; D: validation
evidence). Pending.

## 6. Comparison with our fork (`mmp/sg`) and recommendation

Pending.

## 7. How to run his code

Pending (container venv, flags, e2e test, AIPerf scripts).

## 8. Questions for Hazem

Pending.

## 9. Provenance

Inspection commands were read-only (`ls`, `find`, `git --no-optional-locks`, `docker exec` listings, `docker inspect`).
Cleanup commands are listed in section 4. Agent reports are kept with the job's working files and summarized here.
