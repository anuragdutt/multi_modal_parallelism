"""Nsight Compute on the decode kernels: per-kernel memory and compute utilisation (roofline position).

ncu needs the GPU performance counters, which the NVIDIA driver restricts to administrators unless
``NVreg_RestrictProfilingToAdminUsers=0`` (orion: ``RmProfilingAdminOnly: 1`` in /proc/driver/nvidia/params, so
every ncu run there fails with ERR_NVGPUCTRPERM). ``--check`` probes exactly that and prints the request to
hand to the administrators; the profiling itself runs vLLM's latency benchmark in eager mode (ncu replays
single kernels, which CUDA graphs would hide) and collects the named sections for the kernels matching
``--kernel-regex`` after ``--launch-skip`` launches.

    python -m profiling.ncu --check
    python -m profiling.ncu --model state-spaces/mamba-2.8b-hf --layout split2p2rot --batch-size 8 \
        --kernel-regex 'selective_scan|cross_device_reduce|ncclDevKernel|gemm' --launch-skip 200 --launch-count 40

Artifacts: ``results/ncu/<tag>/<model>/<layout>_b<B>/`` with ``kernels.ncu-rep``, ``raw.csv`` (``--page raw``) and
``summary.csv`` (duration, DRAM and SM throughput %, achieved occupancy, registers, grid/block per kernel).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import LAYOUTS, REPO_ROOT, Environment, engine_args, model_spec

NCU_ROOT = REPO_ROOT / "results" / "ncu"
DEFAULT_SECTIONS = ["SpeedOfLight", "MemoryWorkloadAnalysis", "Occupancy", "LaunchStats"]
SUMMARY_METRICS = {
    "gpu__time_duration.sum": "duration_us",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
    "launch__registers_per_thread": "registers",
    "launch__grid_size": "grid",
    "launch__block_size": "block",
    "dram__bytes.sum": "dram_bytes",
}
ADMIN_REQUEST = """GPU performance counters are restricted to administrators on this node (ERR_NVGPUCTRPERM).
Request for the administrators: allow user-level profiling on the V100 node(s) by setting the driver option
    options nvidia NVreg_RestrictProfilingToAdminUsers=0
in /etc/modprobe.d/ (e.g. nvidia-profiling.conf) and reloading the nvidia modules (or rebooting), per
https://developer.nvidia.com/ERR_NVGPUCTRPERM . Until then ncu cannot run here; nsys traces (profiling.trace) do not need counters."""


def ncu_binary() -> str:
    found = shutil.which("ncu")
    if found:
        return found
    candidate = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "ncu"
    if candidate.exists():
        return str(candidate)
    raise SystemExit("ncu not found: load the CUDA module (source scripts/sg/env.sh)")


def check_permission(env: Environment) -> bool:
    probe = [ncu_binary(), "--metrics", "gpu__time_duration.sum", str(env.python), "-c",
             "import torch; print((torch.ones(1 << 20, device='cuda') * 2).sum().item())"]
    proc = subprocess.run(probe, capture_output=True, text=True, check=False, timeout=600)
    text = proc.stdout + proc.stderr
    if "ERR_NVGPUCTRPERM" in text or "insufficient permission" in text.lower():
        print(ADMIN_REQUEST)
        return False
    if proc.returncode != 0:
        print(text[-2000:])
        return False
    print("ncu can read the GPU performance counters here.")
    return True


def summarize(raw_csv: Path, out_csv: Path) -> int:
    """Condense ncu's raw page into one row per profiled kernel launch."""
    rows = list(csv.reader(raw_csv.open()))
    if len(rows) < 3:
        return 0
    header, units = rows[0], rows[1]
    want = {name: header.index(name) for name in SUMMARY_METRICS if name in header}
    name_idx = header.index("Kernel Name") if "Kernel Name" in header else None
    id_idx = header.index("ID") if "ID" in header else None
    out_rows = []
    for row in rows[2:]:
        rec = {"id": row[id_idx] if id_idx is not None else "", "kernel": row[name_idx] if name_idx is not None else ""}
        for metric, idx in want.items():
            value = row[idx].replace(",", "")
            if metric == "gpu__time_duration.sum" and units[idx] in ("nsecond", "ns"):
                value = str(float(value) / 1e3) if value else value
            rec[SUMMARY_METRICS[metric]] = value
        out_rows.append(rec)
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "kernel", *SUMMARY_METRICS.values()])
        writer.writeheader()
        writer.writerows(out_rows)
    return len(out_rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only probe whether ncu may read the counters")
    parser.add_argument("--model")
    parser.add_argument("--layout", default="split2p2rot", choices=sorted(LAYOUTS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=16)
    parser.add_argument("--kernel-regex", default="selective_scan|selective_state_update|causal_conv1d|cross_device_reduce|ncclDevKernel|gemm|Gemm|rms_norm|elementwise")
    parser.add_argument("--launch-skip", type=int, default=200, help="skip the first launches (prefill, warm-up)")
    parser.add_argument("--launch-count", type=int, default=40)
    parser.add_argument("--sections", nargs="+", default=DEFAULT_SECTIONS)
    parser.add_argument("--run-tag", default="ncu_v100")
    args = parser.parse_args(argv)

    env = Environment()
    if args.check:
        return 0 if check_permission(env) else 2
    if not args.model:
        parser.error("--model is required unless --check")
    if not check_permission(env):
        return 2
    spec = model_spec(args.model)
    out_dir = NCU_ROOT / args.run_tag / spec.short / f"{args.layout}_b{args.batch_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    inner = [str(env.python), "-m", "vllm.entrypoints.cli.main", "bench", "latency",
             "--model", spec.model_id, *engine_args(env, spec, args.layout, eager=True),
             "--batch-size", str(args.batch_size), "--input-len", str(args.input_len), "--output-len", str(args.output_len),
             "--num-iters-warmup", "0", "--num-iters", "1"]
    cmd = [ncu_binary(), "--target-processes", "all", "--kernel-name", f"regex:{args.kernel_regex}",
           "--launch-skip", str(args.launch_skip), "--launch-count", str(args.launch_count),
           *[f"--section={s}" for s in args.sections], "--csv", "--page", "raw", "--log-file", str(out_dir / "raw.csv"),
           "--force-overwrite", "--export", str(out_dir / "kernels"), *inner]
    info = {"command": cmd, "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    with (out_dir / "stdout.log").open("w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT, check=False,
                              env=dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn"), timeout=3 * 3600)
    info["returncode"] = proc.returncode
    if (out_dir / "raw.csv").exists():
        info["kernels"] = summarize(out_dir / "raw.csv", out_dir / "summary.csv")
    (out_dir / "run.json").write_text(json.dumps(info, indent=2))
    print(f"ncu rc={proc.returncode}; {info.get('kernels', 0)} kernel launches summarised -> {out_dir}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
