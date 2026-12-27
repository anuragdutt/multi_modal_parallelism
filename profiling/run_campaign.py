# SPDX-License-Identifier: Apache-2.0
"""Run the whole campaign sequentially: the remaining sweeps, then the cache probes, then the analysis.

  python -m profiling.run_campaign [--models ...] [--layouts ...] [--run-tag spec_bench_v100] [--dry-run]

Each step is the same process the README lists; this file only orders them and waits for an already running
``profiling.sweep`` to finish first. Completed (model, layout, level) artifacts are skipped by the sweep itself, so
the runner can be restarted at any time.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from profiling.config import DEFAULT_LAYOUTS, LOGS_ROOT, MODELS, RESULTS_ROOT, V100_CAMPAIGN, Environment, model_spec
from profiling.sweep import completed_levels, LEVELS

# Order of the V100 campaign (cheap first). The MoE hybrids (Nemotron 3 Nano, Qwen3.5-35B-A3B, Jamba) are not run on
# V100 (sweep plan section 10); pass them with --models on an Ampere/Hopper box.
CAMPAIGN_ORDER = list(V100_CAMPAIGN)


def log(msg: str, path: Path) -> None:
    line = f"== {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def other_sweep_running() -> bool:
    out = subprocess.run(["pgrep", "-f", "profiling.sweep --model"], capture_output=True, text=True).stdout.split()
    return any(int(pid) != __import__("os").getpid() for pid in out)


def run(cmd: list[str], log_path: Path, step_log: Path) -> int:
    log(f"start: {' '.join(cmd)} (log {step_log})", log_path)
    with open(step_log, "ab") as out:
        code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
    log(f"exit {code}: {' '.join(cmd[-4:])}", log_path)
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=CAMPAIGN_ORDER)
    ap.add_argument("--layouts", nargs="+", default=DEFAULT_LAYOUTS)
    ap.add_argument("--run-tag", default="spec_bench_v100_car", help="spec_bench_v100 = the PyNCCL campaign of 2026-12-26")
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    env = Environment()
    env.check()
    py = str(env.python)
    LOGS_ROOT.joinpath("sweeps").mkdir(parents=True, exist_ok=True)
    campaign_log = LOGS_ROOT / "sweeps" / f"campaign_{a.run_tag}.log"
    plan = []
    for model_id in a.models:
        spec = model_spec(model_id)
        pending = [lay for lay in a.layouts
                   if any(c not in completed_levels(RESULTS_ROOT / a.run_tag / spec.short / lay) for c in LEVELS)]
        if pending:
            plan.append(("sweep", [py, "-m", "profiling.sweep", "--model", spec.model_id, "--layouts", *pending, "--run-tag", a.run_tag],
                         LOGS_ROOT / "sweeps" / f"launch_{spec.short}.log"))
    if not a.skip_probes:
        for model_id in a.models:
            spec = model_spec(model_id)
            for lay in a.layouts:
                if not (RESULTS_ROOT / a.run_tag / spec.short / lay / "cache_slots.json").exists():
                    plan.append(("probe", [py, "-m", "profiling.cache_slots", "--model", spec.model_id, "--layout", lay, "--run-tag", a.run_tag],
                                 LOGS_ROOT / "sweeps" / f"probe_{spec.short}_{lay}.log"))
    plan.append(("analyze", [py, "-m", "profiling.analyze", "--run-tag", a.run_tag], LOGS_ROOT / "sweeps" / f"analyze_{a.run_tag}.log"))
    log(f"campaign plan: {len(plan)} steps: " + ", ".join(f"{kind}:{' '.join(c[4:6])}" for kind, c, _ in plan), campaign_log)
    if a.dry_run:
        for kind, cmd, lp in plan:
            print(f"  [{kind}] {' '.join(cmd)}  -> {lp}")
        return 0
    while other_sweep_running():
        time.sleep(30)
    failures = 0
    for kind, cmd, step_log in plan:
        failures += run(cmd, campaign_log, step_log) != 0
    log(f"campaign finished with {failures} failed step(s)", campaign_log)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
