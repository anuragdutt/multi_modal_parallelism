"""Collect the sweep's AIPerf artifacts into one table (CSV + Markdown) with TP-vs-split ratios.

  python scripts/sg/summarize_sweep.py [--bench-dir results/bench] [--out results/sweep/summary]
Rows: model, layout, concurrency, requests, output tokens/request, TTFT avg/p50/p95/p99 (ms), ITL avg/p95 (ms),
request latency avg/p50/p95/p99 (s), request throughput (req/s), output throughput (tok/s), KV usage mean/max (%),
preemptions, max running requests; plus the server's capacity (KV tokens, max concurrency, block size, startup s).
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict


def stat(d, key, field="avg", scale=1.0):
    v = d.get(key)
    if not isinstance(v, dict) or v.get(field) is None:
        return None
    return v[field] * scale


def series_stats(metrics, name):
    m = metrics.get(name) if isinstance(metrics, dict) else None
    if not m:
        return None, None
    values = []
    for s in m.get("series", []):
        for pt in s.get("values", s.get("data", [])):
            if isinstance(pt, dict):
                v = pt.get("value")
            elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                v = pt[1]
            else:
                v = pt
            if isinstance(v, (int, float)):
                values.append(v)
    if not values:
        return None, None
    return sum(values) / len(values), max(values)


def load_row(art):
    prof = json.load(open(os.path.join(art, "profile_export_aiperf.json")))
    name = os.path.basename(art)
    m = re.match(r"(?P<dataset>[^_]+)_(?P<layout>tp4|tp2|split2p2rot|split2p2|split1p1)_(?P<model>.+)_(?P<ts>\d{8}T\d{6}Z)(?:_c(?P<c>\d+))?", name)
    if not m:
        return None
    conc = int(m["c"]) if m["c"] else None
    if conc is None:  # artifacts without a _c<N> tag: take AIPerf's own record of the run
        ic = prof.get("input_config") or {}
        for key in ("concurrency", "loadgen", "load"):
            v = ic.get(key)
            if isinstance(v, dict):
                v = v.get("concurrency")
            if isinstance(v, int):
                conc = v
                break
    row = dict(model=m["model"], layout=m["layout"], concurrency=conc, artifact=name)
    cfg_path = os.path.join(art, "server_config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path)); row["layout"] = cfg.get("layout", row["layout"]); row["server_args"] = cfg.get("args")
    row.update(
        requests=stat(prof, "request_count"),
        output_tokens_avg=stat(prof, "output_sequence_length"),
        ttft_ms=stat(prof, "time_to_first_token"), ttft_p50_ms=stat(prof, "time_to_first_token", "p50"),
        ttft_p95_ms=stat(prof, "time_to_first_token", "p95"), ttft_p99_ms=stat(prof, "time_to_first_token", "p99"),
        itl_ms=stat(prof, "inter_token_latency"), itl_p95_ms=stat(prof, "inter_token_latency", "p95"),
        req_latency_s=stat(prof, "request_latency", scale=1e-3), req_latency_p50_s=stat(prof, "request_latency", "p50", 1e-3),
        req_latency_p95_s=stat(prof, "request_latency", "p95", 1e-3), req_latency_p99_s=stat(prof, "request_latency", "p99", 1e-3),
        req_throughput=stat(prof, "request_throughput"), output_throughput=stat(prof, "output_token_throughput"),
        output_throughput_per_user=stat(prof, "output_token_throughput_per_user"),
    )
    sm_path = os.path.join(art, "server_metrics_export.json")
    if os.path.exists(sm_path):
        metrics = json.load(open(sm_path)).get("metrics", {})
        row["kv_usage_mean"], row["kv_usage_max"] = series_stats(metrics, "vllm:kv_cache_usage_perc")
        _, row["max_running"] = series_stats(metrics, "vllm:num_requests_running")
        _, row["max_waiting"] = series_stats(metrics, "vllm:num_requests_waiting")
        _, row["preemptions"] = series_stats(metrics, "vllm:num_preemptions")
    kv_path = os.path.join(art, "kv_capacity.json")
    if os.path.exists(kv_path):
        kv = json.load(open(kv_path))
        row.update(kv_cache_tokens=kv.get("kv_cache_tokens"), max_concurrency=kv.get("max_concurrency"),
                   block_size=kv.get("block_size"), server_startup_s=kv.get("server_startup_s"))
    return row


def fmt(v, nd=1):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", default="results/bench")
    ap.add_argument("--out", default="results/sweep/summary")
    ap.add_argument("--dataset", default="spec_bench")
    a = ap.parse_args()
    rows = []
    for art in sorted(glob.glob(os.path.join(a.bench_dir, f"{a.dataset}_*"))):
        if os.path.exists(os.path.join(art, "profile_export_aiperf.json")):
            r = load_row(art)
            if r and r["concurrency"] is not None:
                rows.append(r)
    # keep the newest artifact per (model, layout, concurrency)
    latest = {}
    for r in rows:
        latest[(r["model"], r["layout"], r["concurrency"])] = r
    rows = sorted(latest.values(), key=lambda r: (r["model"], r["layout"], r["concurrency"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cols = ["model", "layout", "concurrency", "requests", "output_tokens_avg", "ttft_ms", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms",
            "itl_ms", "itl_p95_ms", "req_latency_s", "req_latency_p50_s", "req_latency_p95_s", "req_latency_p99_s", "req_throughput",
            "output_throughput", "output_throughput_per_user", "kv_usage_mean", "kv_usage_max", "max_running", "max_waiting", "preemptions",
            "kv_cache_tokens", "max_concurrency", "block_size", "server_startup_s", "artifact"]
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    by_model = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_model[r["model"]][r["concurrency"]][r["layout"]] = r
    lines = ["# SpecBench sweep summary", ""]
    for model, levels in by_model.items():
        lines += [f"## {model}", "", "| c | layout | req | out tok | TTFT ms (p95) | ITL ms (p95) | req lat s (p95) | req/s | out tok/s | KV use mean/max | preempt | cap tokens (max conc) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(levels):
            for layout in ("tp4", "split2p2rot", "split2p2", "tp2", "split1p1"):
                r = levels[c].get(layout)
                if not r:
                    continue
                lines.append(f"| {c} | {layout} | {fmt(r['requests'],0)} | {fmt(r['output_tokens_avg'])} | {fmt(r['ttft_ms'])} ({fmt(r['ttft_p95_ms'])}) | "
                             f"{fmt(r['itl_ms'],2)} ({fmt(r['itl_p95_ms'],2)}) | {fmt(r['req_latency_s'],2)} ({fmt(r['req_latency_p95_s'],2)}) | "
                             f"{fmt(r['req_throughput'],2)} | {fmt(r['output_throughput'],0)} | {fmt(r.get('kv_usage_mean'),3)}/{fmt(r.get('kv_usage_max'),3)} | "
                             f"{fmt(r.get('preemptions'),0)} | {fmt(r.get('kv_cache_tokens'),0)} ({fmt(r.get('max_concurrency'))}) |")
        lines += ["", "ratios split / tp4 (output throughput; request latency p95):", ""]
        for c in sorted(levels):
            tp = levels[c].get("tp4")
            for layout in ("split2p2rot", "split2p2"):
                s = levels[c].get(layout)
                if tp and s and tp.get("output_throughput") and s.get("output_throughput"):
                    lines.append(f"- c={c} {layout}: throughput x{s['output_throughput']/tp['output_throughput']:.3f}, "
                                 f"p95 latency x{(s['req_latency_p95_s'] or 0)/(tp['req_latency_p95_s'] or 1):.3f}")
        lines.append("")
    open(a.out + ".md", "w").write("\n".join(lines))
    print(f"{len(rows)} rows -> {a.out}.csv / .md")


if __name__ == "__main__":
    main()
