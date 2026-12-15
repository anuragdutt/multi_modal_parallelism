# Hazem Masarani's SSM/gate split: handover copies

Copied read-only on 2026-12-15 from his environment on guppy (container `vllm-mamba-sg`, id `db558a35677a`,
and `/home/hmasarani`). Nothing here was modified. Large binaries (logits `.pt` dumps, the backed-up
`moe-original.abi3.so`, AIPerf raw logs) stayed in the archive on guppy: `/home/adutt/hazem-handover/`.

| directory | source | content |
|---|---|---|
| `validation/` | container `/mnt/data/` | his validation result JSONs (Nov 22 - Dec 6, 2026) |
| `harness/` | container `/tmp/jamba-sg-validation/` | `run.py`, `compare.py`, `jamba_moe_compat.py` plugin, `jamba_cache_inspector.py`, run logs |
| `launch/` | `~hmasarani/jamba-sg-tp*/experiment.sh` | his AIPerf launch scripts (spec_bench, SPEED-Bench) |
| `aiperf/` | `~hmasarani/jamba-sg-tp-speedbench/artifacts/` | summaries of his two AIPerf runs of Dec 6 (console, json, csv) |
| `prototype_patches/` | `~hmasarani/masarani/*` | uncommitted diffs of his older PyTorch prototypes vs their HEADs |

The code itself is on the fork `anuragdutt/vllm`, branches `hazem/*` (mirrors of `hazemmasarani/vllm`, pushed 2026-12-15),
and in the archive. Analysis: `docs/hazem_handover.md`.
