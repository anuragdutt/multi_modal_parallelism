# SPDX-License-Identifier: Apache-2.0
"""Turn the sweep artifacts into tables and charts: Hazem's notebook logic, for N models x 3 layouts.

Ported from handover/hazem/wip-2026-12-21/home/jamba_benchmark_comparison.ipynb and his Mamba notebook:
``load_run`` reads AIPerf's per-level profile_export_aiperf.json, run_config.json and server_metrics_export.json,
checks completeness, and derives tokens_s, req_s, user_tokens_s, queue_s, running_max, block_size, cache_tokens and
the request / first-token / inter-token statistics; ``improvement_pct`` is his signed comparison against TP.

  python -m profiling.analyze --run-tag spec_bench_v100
Writes results/sweeps/<run-tag>/analysis/{runs.csv, improvement.csv, report.md, *.png}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from profiling.config import LEVELS, MODELS, RESULTS_ROOT, TP_SIZE

BASELINE = "tp4"
CANDIDATES = ["split2p2rot", "split2p2", "tp4-nccl"]   # tp4-nccl: control arm (TP with NCCL-only collectives)
HIGHER = ["tokens_s", "req_s", "user_tokens_s"]
LOWER = [f"{m}_{s}" for m in ["request", "first", "gap"] for s in ["avg", "p50", "p95", "p99"]] + ["queue_s", "error_pct"]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def series(server: dict, key: str):
    items = server["metrics"].get("vllm:" + key, {}).get("series", [])
    return items[0] if items else None


def load_run(folder: Path, model_id: str, layout: str) -> dict:
    """One AIPerf level directory -> one row (Hazem's load_run, assertions kept where the data allows)."""
    report = read(folder / "profile_export_aiperf.json")
    config = read(folder / "run_config.json")
    server = read(folder / "server_metrics_export.json")
    phases = config["cfg"]["phases"]
    # with --warmup-request-count the first phase is the warm-up; Hazem's runs had the profiling phase first
    phase = next((p for p in phases if p.get("name") == "profiling"), phases[-1])
    c = int(folder.name.split("_")[1])
    assert phase["concurrency"] == c, (folder, phase)
    assert report["is_complete"] and not report["was_cancelled"], folder
    assert report["completed_request_count"]["avg"] == phase["requests"], folder
    assert report["request_error_rate"]["avg"] == 0 and not report["error_summary"], (folder, report["error_summary"])
    assert all(report[k]["unit"] == "ms" for k in ["request_latency", "time_to_first_token", "inter_token_latency"])
    assert report["output_token_throughput"]["unit"] == "tokens/sec"

    def avg(metric):
        return report[metric]["avg"]

    cache = (series(server, "cache_config_info") or {}).get("labels", {})
    queue = series(server, "request_queue_time_seconds")
    running = series(server, "num_requests_running")
    usage = series(server, "kv_cache_usage_perc")
    preempt = series(server, "num_preemptions")
    row = dict(model=model_id, layout=layout, concurrency=c,
               tokens_s=avg("output_token_throughput"), req_s=avg("request_throughput"),
               user_tokens_s=avg("output_token_throughput_per_user"),
               completed=avg("completed_request_count"), error_pct=avg("request_error_rate"),
               input_len=avg("input_sequence_length"), output_len=avg("output_sequence_length"),
               output_tokens=avg("total_output_tokens"), active=avg("effective_concurrency"),
               queue_s=queue["stats"]["avg"] if queue else None,
               running_max=running["stats"]["max"] if running else None,
               kv_usage_avg=usage["stats"]["avg"] if usage else None,
               kv_usage_max=usage["stats"]["max"] if usage else None,
               preemptions=preempt["stats"].get("total", preempt["stats"].get("max")) if preempt else None,  # counter
               block_size=int(cache["block_size"]) if "block_size" in cache else None,
               cache_tokens=int(cache["kv_cache_size_tokens"]) if "kv_cache_size_tokens" in cache else None,
               benchmark_s=(avg("benchmark_duration") / (1000 if report["benchmark_duration"]["unit"] == "ms" else 1))
               if "benchmark_duration" in report else None,
               folder=str(folder))
    for stat in ["avg", "p50", "p95", "p99"]:
        row[f"request_{stat}"] = report["request_latency"][stat] / 1000       # seconds
        row[f"first_{stat}"] = report["time_to_first_token"][stat] / 1000     # seconds
        row[f"gap_{stat}"] = report["inter_token_latency"][stat]              # milliseconds
    row["gpu_tokens_s"] = row["tokens_s"] / TP_SIZE
    return row


def latest_levels(layout_dir: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for export in sorted(layout_dir.glob("*/concurrency_*/profile_export_aiperf.json")):
        level = int(export.parent.name.split("_")[1])
        found[level] = export.parent
    return found


def improvement_pct(candidate: pd.Series, baseline: pd.Series, higher_is_better: bool) -> pd.Series:
    direction = 1 if higher_is_better else -1
    pct = direction * 100 * (candidate - baseline) / baseline.where(baseline.ne(0))
    return pct.mask(candidate.eq(baseline), 0.0)


def signed(value) -> str:
    if pd.isna(value):
        return "N/A"
    if value == 0:
        return "0%"
    return f"{value:+.2f}%"


def load_all(run_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    rows, problems = [], []
    for spec in MODELS.values():
        for layout_dir in sorted((run_dir / spec.short).glob("*")) if (run_dir / spec.short).exists() else []:
            if not layout_dir.is_dir():
                continue
            for c, folder in sorted(latest_levels(layout_dir).items()):
                try:
                    rows.append(load_run(folder, spec.short, layout_dir.name))
                except AssertionError as exc:
                    problems.append(f"{folder}: {exc}")
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{folder}: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows), problems


def cache_slot_rows(run_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(run_dir.glob("*/*/cache_slots.json")):
        data = read(path)
        for r in data["ranks"]:
            rows.append(dict(model=path.parent.parent.name, layout=path.parent.name, rank=r["rank"], ssm_layers=r["ssm_layers"],
                             attention_layers=r["attention_layers"], cache_blocks=r["cache_blocks"], cache_groups=r["cache_groups"],
                             mamba_block_size=r["mamba_block_size"], state_mib_per_seq_per_layer=r["mamba_state_bytes_per_seq_per_layer"] / 2**20,
                             state_mib_per_seq_total=r["mamba_state_bytes_per_seq_total"] / 2**20,
                             sequence_slots=r["mamba_sequence_slots"], weight_gib=r["weight_bytes"] / 2**30))
    return pd.DataFrame(rows)


def write_report(run_dir: Path, runs: pd.DataFrame, slots: pd.DataFrame, problems: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "runs.csv", index=False)
    lines = [f"# SpecBench sweep: TP-4 vs SSM/gate split ({run_dir.name})", "",
             "Hazem's AIPerf methodology (completions, streaming, spec_bench, 960 requests per level, OSL 128) with "
             "ignore_eos, CUDA graphs, fp16. Positive percentages favour the split (throughput up, latency down).", ""]
    if problems:
        lines += ["## Incomplete or failed levels", ""] + [f"- {p}" for p in problems] + [""]
    improvements = []
    for model, frame in (runs.groupby("model") if not runs.empty else []):
        frame = frame.set_index(["layout", "concurrency"]).sort_index()
        if BASELINE not in frame.index.get_level_values(0):
            lines += [f"## {model}: no {BASELINE} baseline yet", ""]
            continue
        tp = frame.loc[BASELINE]
        lines += [f"## {model}", "", "### Measurements", "",
                  "| c | layout | out tok/s | req/s | tok/s/user | TTFT p50 / p95 (ms) | ITL avg / p95 (ms) | request avg / p95 / p99 (s) | queue (s) | max running | KV use avg / max | block | cache tokens |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(frame.index.get_level_values(1).unique()):
            for layout in [BASELINE] + CANDIDATES:
                if (layout, c) not in frame.index:
                    continue
                r = frame.loc[(layout, c)]
                f = lambda v, nd=2: "" if pd.isna(v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))  # noqa: E731
                lines.append(f"| {c} | {layout} | {f(r.tokens_s,1)} | {f(r.req_s,3)} | {f(r.user_tokens_s,1)} | "
                             f"{f(r.first_p50*1000,0)} / {f(r.first_p95*1000,0)} | {f(r.gap_avg,2)} / {f(r.gap_p95,2)} | "
                             f"{f(r.request_avg)} / {f(r.request_p95)} / {f(r.request_p99)} | {f(r.queue_s,3)} | {f(r.running_max,0)} | "
                             f"{f(r.kv_usage_avg,3)} / {f(r.kv_usage_max,3)} | {f(r.block_size,0)} | {f(r.cache_tokens,0)} |")
        for cand in CANDIDATES:
            if cand not in frame.index.get_level_values(0):
                continue
            sg = frame.loc[cand]
            common = tp.index.intersection(sg.index)
            imp = pd.DataFrame({k: improvement_pct(sg.loc[common, k], tp.loc[common, k], k in HIGHER) for k in HIGHER + LOWER})
            imp.insert(0, "layout", cand); imp.insert(0, "model", model)
            improvements.append(imp.reset_index())
            lines += ["", f"### {cand} vs {BASELINE} (signed improvement, %)", "",
                      "| c | out tok/s | req/s | tok/s/user | request avg | request p95 | request p99 | TTFT avg | TTFT p95 | ITL avg | ITL p95 | queue |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for c in common:
                i = imp.loc[c]
                lines.append(f"| {c} | " + " | ".join(signed(i[k]) for k in ["tokens_s", "req_s", "user_tokens_s", "request_avg", "request_p95", "request_p99", "first_avg", "first_p95", "gap_avg", "gap_p95", "queue_s"]) + " |")
        lines.append("")
    if not slots.empty:
        lines += ["## Cache geometry per rank (eager probe, same serving settings)", "",
                  "| model | layout | rank | SSM layers | attention layers | blocks | groups | Mamba block | state MiB / seq / layer | state MiB / seq total | sequence slots | weights GiB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in slots.iterrows():
            lines.append(f"| {r.model} | {r.layout} | {r['rank']} | {r.ssm_layers} | {r.attention_layers} | {r.cache_blocks} | {r.cache_groups} | "
                         f"{'' if pd.isna(r.mamba_block_size) else int(r.mamba_block_size)} | {r.state_mib_per_seq_per_layer:.3f} | {r.state_mib_per_seq_total:.2f} | {r.sequence_slots} | {r.weight_gib:.2f} |")
        lines.append("")
    if improvements:
        pd.concat(improvements).to_csv(out_dir / "improvement.csv", index=False)
    (out_dir / "report.md").write_text("\n".join(lines))


def charts(runs: pd.DataFrame, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print("charts skipped (matplotlib unavailable):", exc)
        return
    panels = [("tokens_s", "Output throughput (tok/s)", False), ("request_p95", "p95 request latency (s)", True),
              ("first_p95", "p95 TTFT (s)", True), ("gap_avg", "mean inter-token latency (ms)", False), ("user_tokens_s", "tok/s per user", False),
              ("kv_usage_max", "max KV-cache usage (fraction)", False)]
    styles = {BASELINE: ("o", "-"), "split2p2rot": ("s", "--"), "split2p2": ("^", ":"), "tp4-nccl": ("d", "-.")}
    for model, frame in runs.groupby("model"):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
        for ax, (key, title, logy) in zip(axes.flat, panels):
            for layout, sub in frame.groupby("layout"):
                sub = sub.sort_values("concurrency")
                if sub[key].notna().any():
                    marker, line = styles.get(layout, ("x", "-"))
                    ax.plot(sub.concurrency, sub[key], marker=marker, linestyle=line, label=layout)
            ax.set_xscale("log", base=2); ax.set_xticks(LEVELS); ax.set_xticklabels([str(c) for c in LEVELS])
            if logy:
                ax.set_yscale("log")
            ax.set_title(title); ax.set_xlabel("concurrency"); ax.grid(alpha=.3); ax.legend()
        fig.suptitle(f"{model}: TP-4 vs SSM/gate split (fp16, V100)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{model}.png", dpi=130)
        plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-tag", default="spec_bench_v100")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    run_dir = RESULTS_ROOT / a.run_tag
    runs, problems = load_all(run_dir)
    slots = cache_slot_rows(run_dir)
    out_dir = run_dir / "analysis"
    for p in problems:
        print("  problem:", p)
    if runs.empty and slots.empty:
        print("no usable artifacts under", run_dir)
        return 1
    write_report(run_dir, runs, slots, problems, out_dir)
    if not a.no_charts and not runs.empty:
        charts(runs, out_dir)
    print(f"{len(runs)} level rows, {len(slots)} cache rows, {len(problems)} problems -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
