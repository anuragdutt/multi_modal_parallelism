# SPDX-License-Identifier: Apache-2.0
"""One model, all layouts: start the server, run AIPerf over the concurrency levels, stop, record.

  python -m profiling.sweep --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
  python -m profiling.sweep --model state-spaces/mamba-2.8b-hf --layouts tp4 --levels 1 2 --requests 8   # smoke

Artifacts: results/sweeps/<run-tag>/<model-short>/<layout>/<part>/concurrency_<c>/  (AIPerf's own layout, as in
Hazem's directories), plus server.json (command, startup time, cache_config_info, engine lines) and the server log in
logs/sweeps/. Levels that already have a complete profile_export_aiperf.json are skipped, so a rerun only fills gaps.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from profiling.config import (
    DEFAULT_LAYOUTS,
    LAYOUTS,
    LEVELS,
    LOGS_ROOT,
    REQUESTS_PER_LEVEL,
    RESULTS_ROOT,
    WARMUP_REQUESTS,
    Environment,
    aiperf_command,
    model_spec,
)
from profiling.server import VllmServer, write_json


def utc_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def log(msg: str, path: Path | None = None) -> None:
    line = f"== {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a") as f:
            f.write(line + "\n")


def completed_levels(layout_dir: Path) -> dict[int, Path]:
    """Newest complete AIPerf export per concurrency level under a layout directory."""
    found: dict[int, Path] = {}
    for export in sorted(layout_dir.glob("*/concurrency_*/profile_export_aiperf.json")):
        try:
            report = json.loads(export.read_text())
            level = int(export.parent.name.split("_")[1])
        except Exception:
            continue
        if report.get("is_complete") and not report.get("was_cancelled"):
            found[level] = export.parent  # sorted() puts later parts last -> newest wins
    return found


def run_layout(env: Environment, spec, layout: str, levels: list[int], requests: int, warmup: int, ignore_eos: bool,
               run_dir: Path, sweep_log: Path, eager: bool) -> bool:
    layout_dir = run_dir / layout
    missing = [c for c in levels if c not in completed_levels(layout_dir)]
    if not missing:
        log(f"{layout}: all levels present, skipping", sweep_log)
        return True
    part = layout_dir / f"part_{utc_tag()}"
    server = VllmServer(env, spec, layout, LOGS_ROOT / "sweeps" / f"serve_{spec.short}_{layout}_{utc_tag()}.log", eager=eager)
    log(f"{layout}: starting server for levels {missing} ({' '.join(server.command)})", sweep_log)
    try:
        info = server.start()
    except Exception as exc:  # noqa: BLE001
        log(f"{layout}: SERVER FAILED: {exc}", sweep_log)
        server.stop()
        return False
    log(f"{layout}: server up in {info['startup_s']} s; cache_config {info.get('cache_config')}; "
        f"engine {{kv_cache_tokens: {info['engine'].get('kv_cache_tokens')}, max_concurrency: {info['engine'].get('max_concurrency')}, "
        f"block: {info['engine'].get('attention_block_size')}, graph_capture_s: {info['engine'].get('graph_capture_s')}}}", sweep_log)
    write_json(part / "server.json", info)
    cmd = aiperf_command(env, spec, missing, part, requests=requests, warmup=warmup, ignore_eos=ignore_eos)
    log(f"{layout}: aiperf {' '.join(cmd[2:])}", sweep_log)
    t0 = time.time()
    with open(part / "aiperf_stdout.log", "ab") as out:
        result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=False, env=dict(**__import__("os").environ))
    elapsed = round(time.time() - t0)
    done = completed_levels(layout_dir)
    log(f"{layout}: aiperf exit {result.returncode} after {elapsed} s; complete levels now {sorted(done)}", sweep_log)
    post = server.describe()
    post["aiperf_exit"] = result.returncode
    post["aiperf_seconds"] = elapsed
    write_json(part / "server_after.json", post)
    server.stop()
    log(f"{layout}: server stopped", sweep_log)
    return result.returncode == 0 and all(c in done for c in missing)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layouts", nargs="+", default=DEFAULT_LAYOUTS, choices=sorted(LAYOUTS))
    ap.add_argument("--levels", nargs="+", type=int, default=LEVELS)
    ap.add_argument("--requests", type=int, default=REQUESTS_PER_LEVEL, help="per level (Hazem: 960)")
    ap.add_argument("--warmup", type=int, default=WARMUP_REQUESTS)
    ap.add_argument("--no-ignore-eos", action="store_true", help="Hazem's cap-only behaviour (stop at EOS)")
    ap.add_argument("--run-tag", default="spec_bench_v100")
    ap.add_argument("--eager", action="store_true", help="--enforce-eager (default: CUDA graphs on)")
    a = ap.parse_args(argv)
    env = Environment()
    env.check()
    spec = model_spec(a.model)
    run_dir = RESULTS_ROOT / a.run_tag / spec.short
    run_dir.mkdir(parents=True, exist_ok=True)
    sweep_log = LOGS_ROOT / "sweeps" / f"sweep_{a.run_tag}_{spec.short}.log"
    sweep_log.parent.mkdir(parents=True, exist_ok=True)
    log(f"sweep {spec.model_id} | layouts {a.layouts} | levels {a.levels} | {a.requests} requests/level | "
        f"warmup {a.warmup} | ignore_eos {not a.no_ignore_eos} | dtype {env.dtype} | eager {a.eager} | host {env.host}", sweep_log)
    ok = True
    for layout in a.layouts:
        ok &= run_layout(env, spec, layout, a.levels, a.requests, a.warmup, not a.no_ignore_eos, run_dir, sweep_log, a.eager)
    log(f"sweep finished for {spec.model_id}: {'all layouts complete' if ok else 'INCOMPLETE, rerun to fill gaps'}", sweep_log)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
