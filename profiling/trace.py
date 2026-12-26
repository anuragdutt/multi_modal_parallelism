"""Nsight Systems traces of decode steps, kernel by kernel: TP-4 against the SSM/gate split.

For each (layout, batch size) this runs vLLM's own latency benchmark (``vllm bench latency``: B dummy prompts
of ``--input-len`` tokens, ``--output-len`` generated tokens, one warm-up iteration, then one iteration between
cudaProfilerStart/Stop in every worker) under ``nsys profile`` with CUDA-graph node tracing, so every kernel of
every decode step is recorded per rank, then exports the report to sqlite for ``profiling.analyze_trace``.
The engine gets the sweep servers' settings (dtype, TP 4, layout flags, max-model-len, max-num-seqs, EP), so
the graphs captured here are the ones the sweep measured.

Modes
  graph  (default)  CUDA graphs as in production. Kernels are attributed to decode steps through the NVTX
                    range vLLM's worker puts around each execute_model while its profiler is on.
  eager             ``--enforce-eager --enable-layerwise-nvtx-tracing``: per-module NVTX ranges on top, for
                    attributing kernels to layers and submodules (launch-bound; use it for structure, not time).

Run inside the job, GPUs idle, one invocation at a time::

    python -m profiling.trace --model state-spaces/mamba-2.8b-hf                         # tp4 + split2p2rot; B = 1, 8, 64
    python -m profiling.trace --model state-spaces/mamba-2.8b-hf --mode eager --batch-sizes 8
    python -m profiling.analyze_trace --run-tag traces_v100

Artifacts: ``results/traces/<tag>/<model>/<layout>/b<B>_<mode>/`` with ``trace.nsys-rep``, ``trace.sqlite``,
``run.json``, ``stdout.log`` and ``nsys_cuda_gpu_kern_sum.csv``. Needs ``nsys`` on PATH (the CUDA module,
``scripts/sg/env.sh``); GPU performance counters are not required (unlike ``profiling.ncu``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import LAYOUTS, LOGS_ROOT, REPO_ROOT, Environment, ModelSpec, engine_args, model_spec
from .server import gpu_memory_used_mib

TRACES_ROOT = REPO_ROOT / "results" / "traces"
DEFAULT_LAYOUTS = ["tp4", "split2p2rot"]
DEFAULT_BATCH_SIZES = [1, 8, 64]
NSYS_TIMEOUT_S = 45 * 60


def log(msg: str, path: Path | None = None) -> None:
    line = f"== {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%SZ} {msg}"
    print(line, flush=True)
    if path is not None:
        with path.open("a") as fh:
            fh.write(line + "\n")


def nsys_binary() -> str:
    found = shutil.which("nsys")
    if found:
        return found
    candidate = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nsys"
    if candidate.exists():
        return str(candidate)
    raise SystemExit("nsys not found: load the CUDA module (source scripts/sg/env.sh)")


def bench_command(env: Environment, spec: ModelSpec, layout: str, *, batch_size: int, input_len: int,
                  output_len: int, eager: bool) -> list[str]:
    """vLLM's latency benchmark with the sweep's engine settings plus the CUDA profiler hook."""
    cmd = [str(env.python), "-m", "vllm.entrypoints.cli.main", "bench", "latency",
           "--model", spec.model_id, *engine_args(env, spec, layout, eager=eager),
           "--batch-size", str(batch_size), "--input-len", str(input_len), "--output-len", str(output_len),
           "--num-iters-warmup", "1", "--num-iters", "1", "--profile", "--profiler-config.profiler", "cuda"]
    if eager:
        cmd.append("--enable-layerwise-nvtx-tracing")
    return cmd


def nsys_command(report: Path, inner: list[str]) -> list[str]:
    return [nsys_binary(), "profile", "--output", str(report), "--force-overwrite", "true",
            "--trace", "cuda,nvtx", "--sample", "none", "--cpuctxsw", "none",
            "--trace-fork-before-exec", "true", "--cuda-graph-trace", "node",
            "--cuda-memory-usage", "false", "--stats", "false", *inner]


def wait_for_idle_gpus(timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while True:
        used = gpu_memory_used_mib()
        if not used or max(used) < 1000:
            return
        if time.time() > deadline:
            raise SystemExit(f"GPUs busy ({used} MiB used); another run is active")
        time.sleep(5)


def run_one(env: Environment, spec: ModelSpec, layout: str, batch_size: int, *, mode: str, input_len: int,
            output_len: int, out_dir: Path, sweep_log: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "trace.nsys-rep"
    sqlite = out_dir / "trace.sqlite"
    inner = bench_command(env, spec, layout, batch_size=batch_size, input_len=input_len, output_len=output_len,
                          eager=(mode == "eager"))
    cmd = nsys_command(report, inner)
    run_env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn")
    info = {"model": spec.model_id, "layout": layout, "batch_size": batch_size, "mode": mode, "input_len": input_len,
            "output_len": output_len, "command": cmd, "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    log(f"{layout} B={batch_size} {mode}: nsys run -> {out_dir}", sweep_log)
    wait_for_idle_gpus()
    start = time.time()
    with (out_dir / "stdout.log").open("w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=run_env, cwd=REPO_ROOT,
                              timeout=NSYS_TIMEOUT_S, check=False)
    info["duration_s"] = round(time.time() - start, 1)
    info["returncode"] = proc.returncode
    stdout = (out_dir / "stdout.log").read_text(errors="replace")
    info["profiled_iteration_seen"] = "Profiling with cuda profiler" in stdout
    if proc.returncode != 0 or not report.exists():
        log(f"{layout} B={batch_size} {mode}: FAILED rc={proc.returncode} (see {out_dir / 'stdout.log'})", sweep_log)
        (out_dir / "run.json").write_text(json.dumps(info, indent=2))
        return info
    export = subprocess.run([nsys_binary(), "export", "--type", "sqlite", "--force-overwrite", "true",
                             "--output", str(sqlite), str(report)], capture_output=True, text=True, check=False)
    info["sqlite_ok"] = export.returncode == 0 and sqlite.exists()
    if not info["sqlite_ok"]:
        log(f"{layout} B={batch_size} {mode}: sqlite export failed: {export.stderr.strip()[:300]}", sweep_log)
    stats = subprocess.run([nsys_binary(), "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                            "--output", str(out_dir / "nsys"), "--force-overwrite", "true", str(report)],
                           capture_output=True, text=True, check=False)
    info["stats_ok"] = stats.returncode == 0
    info["report_mib"] = round(report.stat().st_size / 2**20, 1)
    (out_dir / "run.json").write_text(json.dumps(info, indent=2))
    log(f"{layout} B={batch_size} {mode}: done in {info['duration_s']} s, report {info['report_mib']} MiB, "
        f"sqlite {'ok' if info.get('sqlite_ok') else 'MISSING'}", sweep_log)
    wait_for_idle_gpus()
    return info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layouts", nargs="+", default=DEFAULT_LAYOUTS, choices=sorted(LAYOUTS))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--mode", choices=["graph", "eager"], default="graph")
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--run-tag", default="traces_v100")
    parser.add_argument("--redo", action="store_true", help="re-run cells that already have a sqlite export")
    args = parser.parse_args(argv)

    env = Environment()
    spec = model_spec(args.model)
    model_dir = TRACES_ROOT / args.run_tag / spec.short
    LOGS_ROOT.mkdir(parents=True, exist_ok=True)
    sweep_log = LOGS_ROOT / f"trace_{args.run_tag}_{spec.short}.log"
    log(f"traces for {spec.model_id} | layouts {args.layouts} | batch sizes {args.batch_sizes} | mode {args.mode} | "
        f"input {args.input_len} output {args.output_len} | nsys {nsys_binary()}", sweep_log)
    failures = 0
    for layout in args.layouts:
        for batch_size in args.batch_sizes:
            out_dir = model_dir / layout / f"b{batch_size}_{args.mode}"
            if not args.redo and (out_dir / "trace.sqlite").exists():
                log(f"{layout} B={batch_size} {args.mode}: sqlite present, skipping", sweep_log)
                continue
            info = run_one(env, spec, layout, batch_size, mode=args.mode, input_len=args.input_len,
                           output_len=args.output_len, out_dir=out_dir, sweep_log=sweep_log)
            failures += int(info.get("returncode", 1) != 0 or not info.get("sqlite_ok"))
    log(f"traces finished for {spec.model_id}: {failures} failure(s)", sweep_log)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
