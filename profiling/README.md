# profiling/: TP-4 vs SSM/gate split on SpecBench, Hazem's AIPerf methodology

Python only; each step is one process, launched on orion inside the hold job (`bash hpc/orion/on_orion.sh ...`
from the login node, or directly from an `ssh ai-orion` shell). Settings live in `config.py`; see
`docs/sweep_plan_2026-12-26.md` for the reasoning and `handover/hazem/` for the originals being reproduced.

```
# V100 model set (profiling.config.V100_CAMPAIGN): Mamba-2.8B, Nemotron-H-8B-Base-8K (dense Mamba-2 hybrid), Qwen3.5-9B (dense GDN
# hybrid); the MoE hybrids are not run on V100 (sweep plan section 10). `python -m profiling.run_campaign` runs the set under spec_bench_v100_car.
# 1. the sweeps, one model at a time (server per layout, AIPerf over 1..256, 960 requests per level, ignore_eos)
python -m profiling.sweep --model state-spaces/mamba-2.8b-hf
python -m profiling.sweep --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
python -m profiling.sweep --model Qwen/Qwen3.5-35B-A3B
python -m profiling.sweep --model ai21labs/Jamba-v0.1
# 2. cache geometry per rank (eager probe), per model and layout
python -m profiling.cache_slots --model state-spaces/mamba-2.8b-hf --layout tp4      # ... split2p2rot, split2p2
# 3. tables and charts
python -m profiling.analyze --run-tag spec_bench_v100_car            # spec_bench_v100 = the PyNCCL campaign of 2026-12-26
```

`python -m profiling.run_campaign` sequences all of the above (remaining sweeps in the order Mamba, Nemotron, Qwen3.5,
Jamba, then the probes, then the analysis) and waits for an already running sweep first; `--dry-run` prints the plan.
An optional control arm `tp4-nccl` (TP-4 with `--disable-custom-all-reduce`) exists for separating the collective
backend from the placement effect; it is not part of the default layouts.

Reruns only fill missing levels (`results/sweeps/<tag>/<model>/<layout>/part_*/concurrency_<c>/`). A smoke test
of the tooling: `python -m profiling.sweep --model state-spaces/mamba-2.8b-hf --layouts tp4 --levels 1 2 --requests 8 --run-tag smoke`.

What comes from Hazem: the AIPerf flags and 960-per-level methodology (`launch/*.experiment.sh`), the server flags
(`jamba-sg-fair/serve.sh`), the `InspectCache` worker extension (`vllm_fork/benchmarks/benchmark_mamba_sg.py`) and
the notebook loader/metrics (`wip-2026-12-21/home/*_benchmark_comparison.ipynb`). What differs, by decision:
`ignore_eos:true`, CUDA graphs on, EP on for every MoE model, `max_num_seqs 256`, 8 warm-up requests, fp16 on V100.

# 4. decode kernel study: nsys traces, kernel analysis, ncu (when counters are allowed)
#    one process at a time, GPUs idle (not during a sweep or a build)
python -m profiling.trace --model state-spaces/mamba-2.8b-hf                      # tp4 + split2p2rot, B = 1, 8, 64, CUDA graphs
python -m profiling.trace --model state-spaces/mamba-2.8b-hf --mode eager --batch-sizes 8   # per-module NVTX attribution
python -m profiling.analyze_trace --run-tag traces_v100                          # results/traces/traces_v100/<model>/analysis/report.md
python -m profiling.ncu --check                                                  # orion: ERR_NVGPUCTRPERM (admin-only counters) -> request text
python -m profiling.ncu --model state-spaces/mamba-2.8b-hf --layout split2p2rot --batch-size 8   # once counters are allowed

# 5. why MoE hybrids crawl on V100: Triton fused_moe_kernel (no mma on sm70) vs a cuBLAS loop, one GPU
CUDA_VISIBLE_DEVICES=0 python -m profiling.moe_kernel_check                      # results/kernels/moe_kernel_check_*.json
