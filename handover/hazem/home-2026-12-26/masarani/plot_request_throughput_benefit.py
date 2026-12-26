"""Plot SSM/Gate TP request-throughput benefit for Falcon-Mamba and Jamba side by side.

The per-model `comparison.ipynb` notebooks each see only their own benchmark
repository, so a cross-model chart has to re-read both. This script parses the
same AIPerf logs with the same completion checks, keeps the single
`speed_bench_throughput` / ISL 1000 / OSL 128 workload, and draws one grouped
bar chart: Falcon-Mamba and Jamba as the two x-axis groups, one bar per
concurrency level from 16 to 128.

Usage:
    python plot_request_throughput_benefit.py [--out request_throughput_benefit.png]
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Each model's benchmark repository, relative to this file.
MODELS = {
    "Falcon-Mamba": Path("vllm-falcon-benchmarking"),
    "Jamba": Path("vllm-jamba-benchmarking"),
}
# The two result directories compared inside every repository.
RESULT_SETS = {"Regular TP": "regular-tp", "SSM/Gate TP": "ssm-gate-tp"}

# The single workload this chart reports, and the load levels shown as bars.
DATASET = "speed_bench_throughput"
ISL, OSL = 1000, 128
CONCURRENCIES = [16, 32, 64, 128]

# SPEED-Bench run folders look like `speed_bench_throughput_1k_osl128_c16`.
RUN_RE = re.compile(
    r"^(?P<dataset>.+)_(?P<isl>\d+)(?P<isl_unit>[kKmM])_osl(?P<osl>\d+)_c(?P<concurrency>\d+)$"
)
ISL_MULTIPLIERS = {"k": 1_000, "m": 1_000_000}
# Remove terminal color/control characters before parsing log text.
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# The metric row this chart needs, as AIPerf spells it in its final table.
METRIC_ROW = "Request Throughput (requests/sec)"

# Ordinal blue ramp: concurrency is ordered, so the bars run light -> dark.
CONCURRENCY_COLORS = {16: "#86b6ef", 32: "#3987e5", 64: "#256abf", 128: "#104281"}
INK_PRIMARY, INK_SECONDARY = "#0b0b0b", "#52514e"


def parse_run_name(run_name):
    # Normalize abbreviated nominal input lengths (for example, 1k -> 1000).
    match = RUN_RE.match(run_name)
    if match is None:
        return None
    values = match.groupdict()
    multiplier = ISL_MULTIPLIERS[values.pop("isl_unit").lower()]
    return {
        "dataset": values["dataset"],
        "isl": int(values["isl"]) * multiplier,
        "osl": int(values["osl"]),
        "concurrency": int(values["concurrency"]),
    }


def parse_request_throughput(log_path):
    # Return the average request throughput, or None when the run did not finish.
    text = ANSI_RE.sub("", log_path.read_text(errors="replace"))
    # These two markers distinguish a completed run from a partial/interrupted one.
    if "Phase profiling complete" not in text or "NVIDIA AIPerf | LLM Metrics" not in text:
        return None
    # The table row is pipe-delimited; the first statistic column is the average.
    for line in text.splitlines():
        if METRIC_ROW in line:
            cells = [cell.strip() for cell in line.strip("│| ").split("│")]
            if len(cells) >= 2:
                value = cells[1].replace(",", "")
                return None if value in {"N/A", "", "-"} else float(value)
    return None


def collect_runs(repo_root):
    # Gather every completed run in one repository, both implementations.
    rows = []
    for implementation, directory in RESULT_SETS.items():
        for log_path in sorted((repo_root / directory / "results").glob("*/aiperf.log")):
            run_config = parse_run_name(log_path.parent.name)
            if run_config is None:
                continue
            throughput = parse_request_throughput(log_path)
            if throughput is None:
                continue
            rows.append({"implementation": implementation, "requests_per_sec": throughput, **run_config})
    return pd.DataFrame(rows)


def compute_benefits(base_dir):
    # Build one benefit value per model and concurrency, dropping unmatched pairs.
    rows = []
    for model, repo in MODELS.items():
        runs = collect_runs(base_dir / repo)
        if runs.empty:
            print(f"Warning: no completed runs found for {model} under {base_dir / repo}")
            continue
        workload = runs[(runs["dataset"] == DATASET) & (runs["isl"] == ISL) & (runs["osl"] == OSL)]
        matched = workload.pivot(
            index="concurrency", columns="implementation", values="requests_per_sec"
        ).dropna()
        for concurrency in CONCURRENCIES:
            if concurrency not in matched.index:
                print(f"Warning: {model} has no matched pair at concurrency {concurrency}")
                continue
            regular = matched.loc[concurrency, "Regular TP"]
            ssm_gate = matched.loc[concurrency, "SSM/Gate TP"]
            # Higher request throughput is better, so the raw percent change is the benefit.
            rows.append({
                "model": model,
                "concurrency": concurrency,
                "regular_tp": regular,
                "ssm_gate_tp": ssm_gate,
                "benefit_pct": (ssm_gate / regular - 1) * 100,
            })
    return pd.DataFrame(rows)


def plot_benefits(benefit_df, out_path):
    chart = benefit_df.pivot(index="model", columns="concurrency", values="benefit_pct")
    # Keep the groups and bars in the declared order rather than alphabetical/sorted order.
    chart = chart.reindex(index=[m for m in MODELS if m in chart.index],
                         columns=[c for c in CONCURRENCIES if c in chart.columns])

    group_centers = np.arange(len(chart.index))
    # Leave a visible surface gap between adjacent bars and between groups.
    slot = 0.78 / len(chart.columns)
    bar_width = slot * 0.88

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for position, concurrency in enumerate(chart.columns):
        offsets = group_centers + (position - (len(chart.columns) - 1) / 2) * slot
        values = chart[concurrency].to_numpy(dtype=float)
        bars = ax.bar(
            offsets, values, width=bar_width,
            color=CONCURRENCY_COLORS[concurrency], label=str(concurrency),
        )
        # Direct-label every bar: eight marks, so the numbers never crowd.
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9, color=INK_SECONDARY)

    # Bars above zero favor SSM/Gate TP; bars below zero favor regular TP.
    ax.axhline(0, color=INK_PRIMARY, linewidth=1)
    ax.set_xticks(group_centers, labels=list(chart.index))
    ax.set_ylabel("% improvement over TP", color=INK_PRIMARY)
    ax.set_xlabel("Model", color=INK_PRIMARY)
    ax.set_title(
        f"SSM/Gate TP Request Throughput Benefit — {DATASET}, ISL {ISL}, OSL {OSL}",
        color=INK_PRIMARY, fontsize=12,
    )
    ax.legend(title="Concurrency", loc="upper right", frameon=False, ncols=2)
    # Recessive grid on the measured axis only.
    ax.yaxis.grid(True, color="#e6e5e1", linewidth=0.8)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors=INK_SECONDARY, length=0)
    # Headroom so the direct labels do not collide with the title or the axis edge.
    low, high = ax.get_ylim()
    ax.set_ylim(min(low, 0), high * 1.12 if high > 0 else high)

    fig.savefig(out_path, dpi=200)
    print(f"Saved {out_path}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir", type=Path, default=Path(__file__).resolve().parent,
        help="Directory containing the per-model benchmark repositories.",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("request_throughput_benefit.png"),
        help="Path for the rendered chart.",
    )
    args = parser.parse_args()

    benefit_df = compute_benefits(args.base_dir)
    if benefit_df.empty:
        raise SystemExit("No matched runs found; nothing to plot.")
    print(benefit_df.round(2).to_string(index=False))
    plot_benefits(benefit_df, args.out)
    plt.show()


if __name__ == "__main__":
    main()
