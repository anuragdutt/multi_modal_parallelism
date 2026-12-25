# ai-orion bring-up and validation (2026-12-25)

guppy was needed for other work, so the SG development environment was moved the same day to the SBU AI cluster node
`orion` (4x Tesla V100 SXM2 32 GB). No container runtime exists there; the environment is a venv with the same editable
install of `vllm_fork` (branch `mmp/sg-hybrid`, Hazem's Dec 19-21 WIP at bb2a9c1). Operating notes: `hpc/orion/README.md`.
Everything below ran inside the user's GPU hold job (8 CPUs, 62.5 GB RAM) with the scripts in `scripts/sg/`.

## Environment

| item | value |
|---|---|
| node | `orion` (hostname ai01), 72 CPUs, 1.5 TB RAM, 3.5 TB local disk, NFS home |
| GPUs | 4x Tesla V100-SXM2-32GB, compute capability 7.0, NVLink mesh (P2P OK on every pair) |
| driver | kernel module 580.173.02; system libnvidia-ml 580.196.07 (mismatch, see README) |
| toolchain | module cuda/12.6 (nvcc 12.6.20), gcc 13.3, Python 3.12.16 (uv), torch 2.11.0+cu126, triton 3.6.0 |
| vLLM | `0.24.0+mmp.gbb2a9c1.cu126`, editable from `~/multi_modal_parallelism/vllm_fork`, `TORCH_CUDA_ARCH_LIST=7.0` |
| build | 65 min with 8 CPUs (300 ninja steps; flash-attention FA2/FA3 are compiled for sm70 by the sub-project and unused) |
| extensions | `_C`, `_moe_C`, `_rust_tool_parser`, `cumem_allocator`, `fs_io_C`, `spinloop`, `_vllm_fa2_C`, `_vllm_fa3_C` |
| skipped kernels | Machete, Marlin, AllSpark, all cutlass scaled_mm / grouped_mm, NVFP4, dsv3 (need 7.5 to 12.0) |
| serving dtype | float16 everywhere (`MMP_DTYPE`); bf16 and FP8 are unavailable on 7.0 |
| NCCL | P2P on (`NCCL_P2P_DISABLE=0`), unlike guppy |
| models in the NFS cache | mamba-2.8b-hf 11.1 GB, Jamba-v0.1 103.1 GB (added in the evening), Nemotron-3-Nano-30B-A3B-BF16 63.2 GB, Qwen3.5-35B-A3B 71.9 GB (sizes verified against the safetensors indexes) |

## Smoke tests (`scripts/sg/smoke_sg.py`, Mamba-2.8B, float16, eager, 32 prompts, two repetitions)

| layout | load s | tok/s (rep 0) | Mamba cache blocks per rank | layers owned per rank | verdict |
|---|---|---|---|---|---|
| TP-2 | 18.7 | 131 | 1666 | 64, 64 | PASS |
| split 1+1 | 19.3 | 144 | 749 | 0, 64 | PASS |
| TP-4 | 30.0 | 86 | 3820 | 64 x 4 | PASS |
| split 2+2 fixed | 19.3 | 91 | 1835 | 0, 0, 64, 64 | PASS |
| split 2+2 rotated | 20.2 | 128 | 3692 | 32 x 4 | PASS |

PASS = every rank reports the same cache groups, block count and a non-None reorder threshold, and the repetitions
agree beyond fp16 noise. Cross-mode compare (`--compare`): TP-4 vs 2+2 rotated, first token identical 32/32, full
sequence identical 30/32, max |d first logprob| 0.016; TP-2 vs 1+1, 32/32, 28/32, 0.008. Same picture as guppy's
bf16 runs. The tok/s column is a single small batch, not a benchmark. Files: `results/sg/orion_smoke_*.json`.

## Prompt check (`scripts/sg/prompt_check.sh`, float16, eager, 48 tokens)

| model | layout | server up | outcome |
|---|---|---|---|
| mamba-2.8b-hf | tp4 | 66 s | served; "Paris, which is also the capital of the region of Ile-de-France ..." |
| mamba-2.8b-hf | split2p2rot | 50 s | served; identical text to tp4 |
| mamba-2.8b-hf | tp2 | 46 s | served; identical text |
| mamba-2.8b-hf | split1p1 | 46 s | served; identical text |
| Nemotron-3-Nano-30B-A3B-BF16 | tp4 | 820 s | served; "Paris. The Eiffel Tower is located in Paris ..." and a correct one-sentence sky answer |
| Qwen3.5-35B-A3B | tp4 | 621 s | served; "Paris." (then repeats the prompt line) and a correct sky sentence after empty `<think>` tags |

Nemotron's weights load in 84 s from NFS and Qwen3.5's in 31 s; the rest of the 820 s / 621 s is the first-time Triton
compilation of the Mamba-2 / GDN and MoE kernels for sm70 (TritonExperts MoE backend) during the profile run. Qwen3.5 at
TP-4, float16, 4096 max length reports a KV cache of 532,107 tokens (129.9x concurrency). Records:
`results/bench/prompt_check_20261225T094717Z.md` (Mamba), `..._095437Z.md` (Nemotron; Qwen failed there on
transformers 5.27.1), `..._101434Z.md` (Qwen failed on huggingface_hub 2.8.0), `..._101626Z.md` (Qwen served).

## Four-model check, same day (float16, eager, 48 tokens; Triton caches warm from the morning runs)

| model | layout | server up | outcome |
|---|---|---|---|
| mamba-2.8b-hf | tp4 | 106 s | served |
| mamba-2.8b-hf | split2p2rot | 87 s | served, identical text to tp4 |
| Jamba-v0.1 (103 GB fp16, 24.0 GiB weights per GPU) | tp4 | 271 s | served; "Paris, which is also the largest city in the country ..."; KV cache 905,650 tokens at max length 2048 |
| Jamba-v0.1 | split2p2rot | 138 s | served, identical text to tp4; 24.5 GiB per GPU, KV cache 794,624 tokens |
| Nemotron-3-Nano-30B-A3B-BF16 | tp4 | 153 s | served |
| Nemotron-3-Nano-30B-A3B-BF16 | split2p2rot | - | rejected by design: "Mamba SSM-gate parallelism requires a native Mamba-1 or Jamba causal language model" |
| Qwen3.5-35B-A3B | tp4 | 209 s | served |
| Qwen3.5-35B-A3B | split2p2rot | - | rejected by design (same guard) |

Jamba ran with `GPU_MEM=0.95 MAX_MODEL_LEN=2048 MAX_NUM_SEQS=8 EXTRA="--max-num-batched-tokens 2048"`: with 24 GiB of
weights per 32 GB card there is about 6 GB left per GPU for activations and cache, so the default 4096 / 8192-token
settings are not the right ones for Jamba here. The Nemotron and Qwen3.5 split cells are the expected allow-list
rejections of Hazem's code; lifting them is the implementation work in `docs/sg_hybrid_design.md`. Records:
`results/bench/prompt_check_20261225T175710Z.md` and `..._181029Z.md`.

## AIPerf client (`scripts/sg/run_bench.sh tp4 state-spaces/mamba-2.8b-hf`, c=4, 16 requests, OSL 32, spec_bench)

| metric | value |
|---|---|
| request throughput | 9.8 req/s |
| output token throughput | 311 tok/s (156 tok/s per user) |
| TTFT avg / p99 | 193 ms / 289 ms |
| inter-token latency avg / p99 | 6.8 ms / 10.7 ms |

Artifacts: `results/bench/spec_bench_tp4_mamba-2.8b-hf_20261225T095401Z/`. This is a client sanity run, not a result.

## Findings worth keeping

- The fork builds for V100 unchanged: with nvcc < 12.8 its CMake keeps 7.0 in the supported list. CUDA 13 (and the
  torch cu130 wheels used on guppy) dropped Volta, hence cu126 here.
- Hazem's split path (pair-group PRODUCT all-reduce, branch all-reduces through pynccl) runs on NVLink with P2P on;
  the guppy deadlock is a guppy PCIe problem, not a design problem.
- Mamba-2 (Nemotron) in float16 produced coherent text; no NaN handling was needed for these prompts. Keep an eye on
  the SSM state in fp16 during the sweeps (`--mamba-ssm-cache-dtype float32` is the fallback if it ever degrades).
- transformers must stay at 5.12.1 with huggingface_hub 1.21.0 (guppy's pair): with transformers 5.27.1, which
  `requirements/common.txt` allowed, Qwen3.5's HF processor rejected vLLM's text-only profiling prompt at startup, and
  5.12.1 with huggingface_hub 2.8.0 fails before loading. Both pinned in `hpc/orion/bootstrap.sh`.
- `VLLM_ALLOW_INSECURE_SERIALIZATION=1` is required by `smoke_sg.py` (function through `collective_rpc`); the script
  now sets it itself. The guppy container had it in its environment.
- A second `build_vllm.sh` run recompiled all 300 steps instead of being incremental (cancelled after 134 steps,
  the first build's install was kept). To be understood before kernel work starts; Python edits need no rebuild.
- The hold job's 8 CPUs are enough for TP-4 serving plus the AIPerf client at this scale; `hpc/orion/hold.sbatch`
  requests 16 CPUs / 200 GB for the next resubmission.
- `module load slurm` in `~/.bashrc` prints an Lmod error inside compute-node shells (the module exists only on the
  login node); harmless.
