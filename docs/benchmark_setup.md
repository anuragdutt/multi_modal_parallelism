# Server/client throughput setup (the NVIDIA AIPerf layout)

Everything runs on guppy in the `mmp-sg` container: the vLLM server from the editable checkout (`vllm_fork`, branch
`mmp/main`) and the AIPerf client in a venv on the repo mount (`.aiperf-venv`, created by `scripts/sg/setup_client.sh`,
aiperf 0.14). Host port 8001 maps to the server's 8000.

| piece | script | notes |
|---|---|---|
| server | `scripts/sg/serve.sh <layout> <model>` (inside the container, detached) | layouts `tp4`, `tp2`, `split2p2`, `split2p2rot`, `split1p1`; records `results/bench/current_server.json` with every flag, git SHAs, NCCL env, GPU |
| client | `scripts/sg/bench.sh` (inside the container) | `DATASET=spec_bench` (the AIPerf public dataset of the NVIDIA tutorial) or `speed_bench_throughput_1k`; `CONCURRENCY`, `OSL` (128), `REQUESTS`, `ignore_eos`; copies the server config into the artifact dir |
| driver | `scripts/sg/run_bench.sh <layout> <model> [VAR=value ...]` (on the host) | starts the server, waits for `/v1/models`, runs the client, stops the server |
| stop | `scripts/sg/stop_server.sh` | kills the server and engine workers; GPUs should read about 4 MiB |

Transport: as of 2026-12-17 NCCL peer-to-peer over PCIe is broken on guppy (2-rank communicators hang or fault), so
`NCCL_P2P_DISABLE=1` is the default in `serve.sh` / `run_bench.sh` and every layout runs on the shared-memory transport.
The "P2P on" fair-baseline condition of `docs/sg_one_collective_design.md` 9.3 cannot be run until P2P works again;
the server config records the NCCL env of every run.

Models and their state in the NFS HF cache (`/home/adutt/.cache/huggingface`, mounted at `/hf`):

| model | HF id | architecture in the fork | cache |
|---|---|---|---|
| Mamba-2.8B | `state-spaces/mamba-2.8b-hf` | `MambaForCausalLM` (SG-capable) | present |
| Falcon-Mamba-7B | `tiiuae/falcon-mamba-7b` | `FalconMambaForCausalLM` (SG-capable) | present |
| Jamba-v0.1 | `ai21labs/Jamba-v0.1` | `JambaForCausalLM` (SG-capable) | weights deleted 2026-12-15; re-download (97 GB) before use |
| Nemotron 3 Nano 30B-A3B | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | `NemotronHForCausalLM` (Mamba-2 hybrid MoE, 52 layers; stock TP only) | complete 2026-12-17 (13 shards, 60 GB; the earlier entry was a 9 GB partial) |
| Qwen3.5-35B-A3B | `Qwen/Qwen3.5-35B-A3B` | `Qwen3_5MoeForConditionalGeneration` (40 layers: 30 GDN + 10 attention, 256 experts top-8; stock TP only) | complete 2026-12-17 (14 shards, 68 GB) |

Layouts with `split` are accepted only for Mamba-1 models (`model.py` allow-list); Nemotron and Qwen3.5 run `tp4`/`tp2`.

Client state: `.aiperf-venv` created 2026-12-17 inside `mmp-sg` with aiperf 0.14.0.
