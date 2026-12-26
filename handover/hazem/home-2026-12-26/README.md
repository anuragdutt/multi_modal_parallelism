Hazem's two AIPerf analysis notebooks, copied read-only from guppy:/home/hmasarani on 2026-12-26:
`jamba_benchmark_comparison.ipynb` (Jamba-v0.1, TP vs SG-TP, 10 concurrency levels, 960 requests each) and
`mamba_benchmark_comparison.ipynb` (Mamba-2.8B, same methodology). Their loader and metric code is ported in
`profiling/analyze.py`. The AIPerf artifacts they read stay on guppy (`~hmasarani/{jamba,mamba}-{tp,sg-tp}/artifacts`).
