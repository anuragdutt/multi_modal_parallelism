# Hazem's work in progress, captured 2026-12-21 (read-only)

Source: container `vllm-mamba-sg` (`db558a35677a`), working tree `/vllm` at commit 55ce7fb with uncommitted changes
dated Dec 19-21; `/mnt/data/sg-tp-results`, `/mnt/data/jamba-sg-fair.zip`; his home `jamba-tp/`, `jamba-sg-tp/`,
`jamba-sg-tp-old/` AIPerf artifacts and `jamba_benchmark_comparison.ipynb`. GitHub still ends at 55ce7fb (Dec 1); a new
branch `mod-ssm-gate` created 2026-12-21 points at that same commit. The working tree is committed as
`anuragdutt/vllm` branch `mmp/hazem-wip-20261221` for reference.

- `wip_tracked.patch`, `new/`: the 16-file diff and the two new files (`ops/sg_projection.py`, `benchmarks/benchmark_mamba_sg.py`).
- `jamba-sg-fair/`: his fairness comparison on Jamba-v0.1 (README, timings, accuracy, server configs, harness; logits `.npz` and logs left in the archive on guppy).
- `results/sg-tp-results/`: reference checks, synthetic benchmarks (`benchmark_mamba_sg.py` outputs), Jamba resident/offload/full-bf16 JSONs, `vllm-sg.patch`, `reproduce.sh`.
- `home/`: AIPerf SpecBench artifacts (summaries only) for TP, old SG and new SG on Jamba, and the comparison notebook.

Headline (his `jamba-sg-fair/timings.csv`, Jamba-v0.1 fp16, TP 4, EP, eager, `NCCL_P2P_DISABLE=1`, 128-token prompts,
16 greedy tokens): rotated SG vs TP +25.5% at 1 concurrent request, +16.8% at 2, +2.9% at 4, -7.0% at 8, -12.1% at 16,
-14.8% at 32. AIPerf SpecBench (OSL 512, per-user output tok/s): +19% at 1, +21% at 2, +16% at 4, -5% at 16, -7% at 32,
-12% at 128, -14% at 256.
