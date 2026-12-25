# ai-orion: the second development site (SBU AI cluster, Slurm, 4x Tesla V100 SXM2 32 GB)

Set up on 2026-12-25 when guppy was needed for other work. There is no container runtime on the cluster (no Docker,
Singularity/Apptainer, Enroot, Podman or Charliecloud on the login node or the compute nodes: not on PATH, not a
package, not a module, not under /shared or /opt), and a rootless install is blocked too: Ubuntu 24.04 ships with
`kernel.apparmor_restrict_unprivileged_userns=1`, `unshare -U -r` fails with EPERM and there are no subuid/newuidmap
entries, so every runtime that relies on user namespaces (Apptainer non-setuid, rootless Podman, Enroot, Charliecloud)
cannot start. Only PRoot-style runtimes such as udocker would work without admin help. The guppy container is therefore
replaced by a plain Python venv in the cluster home; the same scripts run in both places through `scripts/sg/env.sh`,
which detects the mode (`docker`, `docker-inside`, `local`).

## Layout on the cluster (NFS home, shared by the login node and every compute node)

| what | where |
|---|---|
| project repo (this checkout) | `~/multi_modal_parallelism`, submodule `vllm_fork` on branch `mmp/sg-hybrid` |
| Python 3.12 venv, torch 2.11.0+cu126, editable vLLM | `~/mmp-venv` (`vllm` and `python` on PATH once env.sh is sourced) |
| HF cache | `~/.cache/huggingface` (Mamba-2.8B, Jamba-v0.1, Nemotron 3 Nano 30B-A3B BF16, Qwen3.5-35B-A3B) |
| CMake build dir, cargo target | `/tmp/<user>-mmp-build` on orion's local disk (3.5 TB); rebuilt if the node is wiped |
| NVML fix | `~/nvml-<driver>` (user-space library + nvidia-smi matching the node's kernel module) |
| AIPerf 0.14 | `~/multi_modal_parallelism/.aiperf-venv` |
| logs, results | `~/multi_modal_parallelism/logs`, `results/bench` (same paths as on guppy) |

## Storage and what survives the 7-day job rollover

- **Home (`/home/adutt`) is NFS (`172.19.0.100:/aihome`, 105 TB volume), mounted identically on the login node and every
  compute node, and independent of any Slurm allocation.** The venv, the repo with its compiled extensions, the HF
  cache, AIPerf artifacts and logs all live there, so a new hold job (or a job on another node) needs nothing rebuilt.
- **Quota: 500 GB per user by policy** (ai.stonybrook.edu Computing Resources: "capped at 500 GB but can be temporarily
  increased to accommodate special requests"; "retain only the datasets you are actively working on", long-term storage
  elsewhere). The NFS server does not answer `quota` RPCs, so usage is tracked with `du -sh --apparent-size ~`.
  On 2026-12-25: about 245 GiB, of which the four checkpoints are 232 GiB (Mamba 11, Jamba 103, Nemotron 63,
  Qwen3.5 72 GB). Roughly half of the quota is used.
  Increase requests: aiadmins@cs.stonybrook.edu or tickets.cs.stonybrook.edu.
- **No scratch or project filesystem exists.** `/shared` (126 GB, admin software: conda, modules) is not for user data.
- **orion's local disk** (3.5 TB ext4 root, `/tmp`) survives job boundaries: Slurm runs no epilog and no job container,
  and other users' files from weeks ago are still there. But systemd removes `/tmp` entries unused for 30 days and
  empties it at boot. Only the CMake build directory (`/tmp/adutt-mmp-build`, 6.4 GB) is kept there; losing it costs a
  65-minute rebuild, nothing else, because the editable install's `.so` files sit in the home checkout.
- The home filesystem is a storage appliance export (`/aihome *`) with appliance-style `.snapshot` directories
  (`~/.snapshot`, `/home/.snapshot`), but they list no snapshots, so assume no backups: results go to GitHub (the
  repo), anything else important gets copied off the cluster.

## Daily use

```
ssh ai-orion                      # from etracker1: attaches a shell to your running hold job on orion (env.sh auto-sourced)
cd ~/multi_modal_parallelism
bash scripts/sg/pull.sh           # update repo + fork; tells you whether a rebuild is needed
nvidia-smi                        # works (NVML fix on PATH)
EAGER=1 bash scripts/sg/serve.sh tp4 state-spaces/mamba-2.8b-hf &     # server, port 8000, float16
bash scripts/sg/bench.sh          # AIPerf client against it (CONCURRENCY, OSL, REQUESTS, DATASET as on guppy)
bash scripts/sg/stop_server.sh
MODELS="state-spaces/mamba-2.8b-hf" LAYOUTS="tp4 split2p2rot" bash scripts/sg/prompt_check.sh
python scripts/sg/smoke_sg.py --mode split --tp 4 --ssm 2 --gate 2 --rotate
```

From the login node (or `ssh -o RemoteCommand=none ai-orion` from etracker1), `bash hpc/orion/on_orion.sh <cmd>`
runs one command inside the hold job. Processes started inside an interactive `srun` shell die with that shell, so
long servers and sweeps go in a `tmux` on the login node that keeps the `srun` attached, or through `on_orion.sh`.

## First-time setup and rebuilds

```
bash hpc/orion/bootstrap.sh       # idempotent: uv, venv, torch cu126, deps, rust, NVML fix, aiperf, ~/.bashrc block
bash hpc/orion/build.sh           # compiles the fork's kernels for arch 7.0 inside the hold job (~1 h with 8 CPUs)
```

Python-only changes in `vllm_fork` are live immediately (editable install). Rebuild only when `pull.sh` says the
kernel sources changed. A CPU-only Slurm job for the build is not practical: the queue is weeks deep, so the build
uses the hold job's CPUs.

## What is different on V100 (and why)

- **float16 everywhere.** Compute capability 7.0 has no bf16 and no FP8, so `MMP_DTYPE=float16` and quantized
  checkpoints are out of scope here. Hazem's Jamba numbers were also fp16. vLLM refuses `--dtype bfloat16` on this GPU.
- **CUDA 12.6 toolchain, torch cu126.** CUDA 13 dropped Volta; the fork's CMake keeps 7.0 in its arch list only for
  CUDA < 12.8, so this combination is the one that builds. `hpc/orion/build.sh` sets `TORCH_CUDA_ARCH_LIST=7.0`.
- **No flash-attention, FlashInfer unused.** Both need Ampere or newer; attention layers (Jamba, Nemotron, Qwen3.5)
  use vLLM's Triton backend, and `VLLM_USE_FLASHINFER_SAMPLER=0`. Triton 3.6 compiles and runs on sm70 (checked).
- **NCCL P2P stays on.** The four V100s form an NVLink mesh (NV1/NV2 on every pair, P2P OK on all pairs), unlike
  guppy's broken PCIe P2P; env.sh sets `NCCL_P2P_DISABLE=0` here and `1` on guppy.
- **Driver/library mismatch on the nodes.** The kernel module is 580.173.02 while the system libnvidia-ml is
  580.196.07, so stock nvidia-smi and pynvml fail. env.sh prepends `~/nvml-<kernel version>` when it exists; the
  bootstrap fetches it from NVIDIA's archive. If the admins reboot the node onto a newer module, rerun the bootstrap.
- **transformers 5.12.1 and huggingface_hub 1.21.0 are pinned** (the guppy image's pair). `requirements/common.txt`
  lets both float: transformers 5.27.1 made Qwen3.5's `Qwen3VLProcessor` reject vLLM's text-only profiling prompt
  ("Found 1 <|image_pad|> tokens in the text but no images were passed"), and transformers 5.12.1 with
  huggingface_hub 2.8.0 fails at import inside transformers' `kernels` hub integration ("Either a revision or a
  version must be specified"); the 1.21.0 pin resolves it.
- **protoc is user-local.** The fork's Rust server crate (`rust/src/server`) needs the protobuf compiler, absent on the
  cluster; the bootstrap installs a prebuilt `protoc` into `~/.local/bin` and env.sh exports `PROTOC`.
- **Resources come from the hold job.** The Dec 2026 chain (`sbatch --wrap "sleep 7d"`, jobs 112409 then 113955-58)
  holds 4 GPUs with 8 CPUs and 62.5 GB; `hpc/orion/hold.sbatch` is the same hold with 16 CPUs / 200 GB for the next
  resubmission.

## Gotcha: `srun` reads stdin

`srun` forwards its stdin to the job step. A script piped into `bash -s` over ssh that calls `srun` (directly or via
`on_orion.sh`) loses the rest of itself to the step. Use `srun --input=none`, redirect `< /dev/null`, or run scripts
from files. `build.sh` and `bootstrap.sh` do this themselves.
