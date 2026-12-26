# Development workflow for the vLLM fork (one checkout, built from source, editable)

The vLLM code that runs in `mmp-sg` is the git checkout `vllm_fork/` of this repository (submodule of
`anuragdutt/vllm`, branch `mmp/sg`), mounted into the container at `/workspace/vllm_fork` and installed editable there.
Its compiled extensions are built inside the container from the checkout's own kernel sources; the image carries no
prebuilt vLLM at all.

## First time on a machine
```bash
git clone --recurse-submodules git@github.com:anuragdutt/multi_modal_parallelism.git && cd multi_modal_parallelism
docker/sg/build.sh                         # images mmp:sg-replica and mmp:sg-src (toolchain only), ~10 min
docker/sg/run.sh                           # container mmp-sg; prints "vLLM is not built yet" the first time
docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh      # 30-60 min: compiles for sm_86, installs editable
docker exec -e CUDA_VISIBLE_DEVICES=0,1 -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 mmp-sg \
  python3 /workspace/scripts/sg/smoke_sg.py --mode sg --out /workspace/results/sg/smoke_sg.json   # regression gate
```

## Every change
1. Edit files under `vllm_fork/` (on the host or inside the container; same files).
2. Python change: it is live immediately. Kernel change (`csrc/`, CMake): `docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh` (incremental).
3. Commit and push the fork, then pin it in this repo:
   ```bash
   git -C vllm_fork add -A && git -C vllm_fork commit -m "..." && git -C vllm_fork push origin mmp/sg
   git add vllm_fork && git commit -m "vllm_fork: <what changed>" && git push
   ```
   Every vLLM change is pushed immediately (project rule).
4. Re-run the smoke test before relying on a change.

## Pulling someone else's change
```bash
git pull && git submodule update --init --remote vllm_fork   # or: git -C vllm_fork pull origin mmp/sg
docker/sg/run.sh                                            # container already up: nothing to do for Python changes
docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh  # only if csrc/ or CMake files changed
```

## Where things are inside the container
| path | what |
|---|---|
| `/workspace` | this repository (bind mount of the host checkout) |
| `/workspace/vllm_fork` | the vLLM checkout; `vllm/*.so` and `vllm/_version.py` are build products, ignored by git |
| `/build` | host-local disk (`/tmp/mmp-build-<user>`): cmake build dir, FetchContent deps (cutlass, vllm-flash-attn), ccache, cargo target; `vllm_fork/build` and `vllm_fork/.deps` are symlinks into it, excluded through `.git/info/exclude` |
| `/hf` | the host HF cache (`HF_HOME`) |
| `/workspace/.container_home` | `HOME` inside the container (Triton cache, pip user site) |

## Build knobs (environment of `build_vllm.sh`)
`TORCH_CUDA_ARCH_LIST` (default `8.6` for the A6000s; `8.6;9.0a` to also cover H200), `MAX_JOBS` (32), `NVCC_THREADS` (2),
`SETUPTOOLS_SCM_PRETEND_VERSION` (0.24.0; the shallow submodule has no tags). The build downloads CUTLASS and
vllm-flash-attn sources at the commits pinned by vLLM's CMake files, so it needs network access the first time.

## Switching to another base version later
A branch on a newer upstream (e.g. for the Qwen3.5 work) needs the matching base image for torch/CUDA: change `BASE`
in `docker/sg/Dockerfile`, point the submodule at the new branch, rebuild the image and run `build_vllm.sh`. The
mechanism is identical.

## Build record (guppy, 2026-10-27)
Image `mmp:sg-src` (36.4 GB: base v0.24.0 with the prebuilt vLLM removed, CUDA 13.0 dev libraries, cmake/ninja/ccache,
Rust stable). First from-source build of `mmp/sg` at `558de61`: 19 minutes with `MAX_JOBS=32 NVCC_THREADS=2
TORCH_CUDA_ARCH_LIST=8.6` (336 build steps; `_C_stable_libtorch`, `_moe_C_stable_libtorch`, `cumem_allocator`,
`spinloop`, `_rust_tool_parser`, `vllm_flash_attn/_vllm_fa2_C` and `_vllm_fa3_C`). `_qutlass_C` is not built for sm_86
and vLLM logs a harmless warning about it. Build products on the host: `/tmp/mmp-build-adutt` (deps 3.3 GB, cargo 2 GB,
ccache 0.5 GB). The first attempt failed at CMake configure with `CUDA_nvrtc_LIBRARY NOTFOUND` because the runtime base
image has no NVRTC dev library; `cuda-nvrtc-dev-13-0` + `cuda-libraries-dev-13-0` fixed it.
Smoke test on this build (`results/sg/smoke_{sg,tp}_src.json`): SG rank check (1, 1) on both ranks, SG repeats
bit-identical, SG vs TP first token 32/32, max |d logp0| 0.107. TP repeats differed on 15/32 sequences after token 8 to
110 with first-token agreement 32/32 and max |d logp0| 0.161: batch-composition noise, which is why the smoke test's
repeat criterion is noise-bounded rather than exact.

## 2026-12-17: the fork now tracks `mmp/main` (Hazem's Dec design on upstream 3034c8d38)

- `vllm_fork` points at branch `mmp/main` of `anuragdutt/vllm`, created from `hazem/switch-ssm-gate` (55ce7fb). Our
  July branch `mmp/sg` stays for history. Hazem's six branches are mirrored as `hazem/*`.
- One command on the host updates everything: `bash scripts/sg/pull.sh` (pulls the repo, moves the submodule, and tells
  you whether kernel sources changed). Python changes are live in `mmp-sg` at once; a kernel change needs one
  `docker exec mmp-sg bash /workspace/docker/sg/build_vllm.sh` (20-30 min, incremental afterwards).
- Build products (build dir, deps, ccache, cargo) live in the docker named volume `mmp-build` on local disk, so they
  survive container recreation and the `/tmp` reaper that wiped the old `/tmp/mmp-build-<user>` directory.
- `build_vllm.sh` removes stale compiled extensions from the checkout before building and labels the install
  `0.24.0+mmp.g<sha>`.
- The smoke test speaks the new flags: `scripts/sg/smoke_sg.py --mode split --tp 2|4 [--rotate]`.

Build record for `mmp/main` @ 55ce7fb (2026-12-17, guppy, `mmp:sg-src`): 20 min, 330 compile steps, extensions
`_C_stable_libtorch`, `_moe_C_stable_libtorch`, `_rust_tool_parser`, `cumem_allocator`, `fs_io_C`, `spinloop`,
`vllm_flash_attn/_vllm_fa2_C` (+fa3); first build after the base change needed network for the vllm-flash-attn tag.
Verification: `vllm.__file__` under `/workspace/vllm_fork`; a Python-only commit (a2da148) pulled afterwards was live
without a rebuild; `vllm serve --help=all` lists the four SG options; smoke `split 1+1` vs `tp 2` on Mamba-2.8B: PASS,
first token 32/32, 187 vs 192 tok/s. Open: `split 2+2` (TP 4) deadlocks in the first forward of the profile run in our
container (2-rank `out_proj` all-reduce on the branch groups never completes; watchdog timeout after 10 min);
diagnosis in progress (payload size and NCCL transport experiments).

## 2026-12-17: NCCL peer-to-peer deadlock on guppy, and the workaround

Symptom: `--mode split --tp 4` (Hazem's 2+2) hung in the first forward in our container; the NCCL watchdog named the
2-rank `out_proj` all-reduce on the branch groups. Bisection with `scripts/sg/repro_subgroup_min.py` and
`scripts/sg/repro_branch_collectives.py`: a 4-rank all-reduce works; a 2-rank `new_group` all-reduce hangs, or dies with
`CUDA error: an illegal memory access`, in our container **and in Hazem's**, regardless of all-to-all vs send/recv,
communicator init order, `NCCL_P2P_LEVEL=SYS`, `NCCL_SHM_DISABLE`, `NCCL_CUMEM_ENABLE=0`, `NCCL_PROTO=Simple`. It works
with `NCCL_P2P_DISABLE=1`. Conclusion: NCCL's PCIe peer-to-peer path between GPU pairs is broken on this host now; his
2+2 runs of Nov 29-30 and our Nov 1 microbenchmark (pynccl pair groups, P2P on) did not hit it, so the host state
changed since (driver 550.163.01, uptime since Nov 7; cause not identified, no root access). Confirmation: the same
`microbench_layer.py` run with `NCCL_P2P_LEVEL=SYS` that completed in 50 s on Nov 1 now hangs in its first collectives
(2026-12-17, four processes spinning at 100 percent for 40 minutes until killed), so the breakage is host-wide and not
specific to torch process groups.
Workaround (in place): `NCCL_P2P_DISABLE=1` is the default in `docker/sg/run.sh`, `env.list.example`, `serve.sh` and
`run_bench.sh`; pass `-e NCCL_P2P_DISABLE=1` to `docker exec` for ad-hoc runs. With it, 2+2 fixed and rotated pass the
smoke test against TP 4 (first token 32/32, max |d logp0| 0.057). Consequence for benchmarks: every layout runs on the
shared-memory transport; the "P2P on" fair-baseline condition of `docs/sg_one_collective_design.md` 9.3 is not
available until P2P works again. Code-level fix to consider (matrix C11): give the branch groups a pynccl device
communicator instead of raw `torch.distributed` on PCIe P2P.

## 2026-12-21: working branch `mmp/sg-hybrid` (Hazem's Dec 19-21 WIP as the base for the Mamba-2 / GDN extension)

- `anuragdutt/vllm` branches: `mmp/hazem-wip-20261221` = his uncommitted container tree captured read-only (reference,
  never rebased); `mmp/sg-hybrid` = our working branch, started from it. `vllm_fork` now tracks `mmp/sg-hybrid`.
- The WIP changes no kernel sources, so the editable build from 2026-12-17 (base 3034c8d38) stays valid: `pull.sh`
  reports "no rebuild needed". `ops/sg_projection.py` is Triton (JIT).
- What the WIP brings (see `handover/hazem/wip-2026-12-21/README.md`): pair-group PRODUCT all-reduce as the exchange
  for equal role sizes, pynccl communicators on the branch and pair groups, rotation by gate set per mixer, the
  padded-prefill cache-index fix, merging of rotated SSM cache groups in hybrids, `--sg-custom-projections`.
- Plan (approved 2026-12-21): Phase 0 calibrate on Jamba against his fairness numbers; Phase 1 mixer-agnostic SG core;
  Phase 2 Nemotron 3 Nano (Mamba-2); Phase 3 Qwen3.5-35B-A3B (GDN); Phase 4 measurement. Kernel fusions and nsys
  profiling come after the extension works.
- Constraints set by the user on 2026-12-21: role sizes 1+1, 2+2 and 4+4 only (equal roles; 4+4 designed for, not
  testable on the 4-GPU host); speculative decoding ignored; one precision end to end, bf16 (no fp32 validation paths,
  no mixed-precision branches; accuracy is not the goal); quantization is allowed wherever a model needs it to fit.

## 2026-12-21: health check of the WIP base and the design document

- `docs/sg_hybrid_design.md`: file-and-line design for the Mamba-2 (Nemotron) and GDN (Qwen3.5) extension on
  `mmp/sg-hybrid` (core package `layers/mamba/sg/`, adapters, wiring, runner generalisation, tests, 10-PR checklist).
- Health check on `mmp/sg-hybrid` (= his WIP) in `mmp-sg`: his e2e suite 6 passed, 1 failed
  (`test_mamba_ssm_gate_logits_match_tensor_parallel`, the 2-GPU Mamba 1+1 case); our smoke `split 2+2` fixed and rotated
  PASS; the TP 4 smoke and the P2P check (pynccl pair path with P2P on) did not complete. All of these ran while four
  unrelated GPU processes of the host user (a translation job) held 17-32 GB per GPU, so the failure and the two
  incomplete cells are unattributed until rerun on idle GPUs.
- Design note on EP: with EP on and the default `all2all_backend` (`allgather_reducescatter`) vLLM runs the MoE layers
  sequence-parallel (`use_sequence_parallel_moe`), and the decoder layer reduce-scatters the mixer output as a TP-wide
  partial sum. Under the split the mixer output is already complete on every rank, so that reduce-scatter must become a
  plain sequence chunk (one small change per model); with it, EP stays on for both layouts as decided.

## 2026-12-25: second site ai-orion (SBU AI cluster, Slurm, 4x V100 SXM2 32 GB), guppy released

guppy was needed for other work, so the development environment moved to the AI cluster node orion (`ssh ai-orion`
from etracker1 attaches to the running GPU hold job). The cluster has no container runtime, so the mmp-sg container is
replaced by a venv (`~/mmp-venv`, torch 2.11.0+cu126) with the same editable install of `vllm_fork`; the scripts in
`scripts/sg/` are shared and pick their mode from `scripts/sg/env.sh` (`docker`, `docker-inside`, `local`). Everything
specific to the cluster (bootstrap, build inside the hold job, hold-job template, V100 differences: float16 only,
CUDA 12.6, no flash-attention/FlashInfer, NCCL P2P on, NVML mismatch fix) is in `hpc/orion/README.md`. The guppy
containers `mmp-sg` and `mmp-dev` were stopped, not removed; `docker start mmp-sg` brings that site back unchanged.

### Kernel changes on orion (csrc/)

`bash hpc/orion/build_incremental.sh` from the login node: CMake + Ninja into `/tmp/<user>-mmp-build/cmake-build-release` with ccache
(`~/.cache/ccache`, survives job rollovers), `install` target copies the `.so` files into `vllm_fork/vllm` (the editable install).
First build 60 min on the hold job's 8 CPUs; later ones minutes. Python-only changes need no build. Pull with
`bash hpc/orion/pull.sh` (handles result files that already exist on orion untracked).
