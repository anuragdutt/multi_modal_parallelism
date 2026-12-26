"""Compare two sweep run tags cell by cell (same model, layout and concurrency): before/after a code change.

Example: the campaign (`spec_bench_v100`, PyNCCL for the split's collectives) against the rerun with the custom
all-reduce (`spec_bench_v100_car`):

    python -m profiling.compare_tags --before spec_bench_v100 --after spec_bench_v100_car --model mamba-2.8b

Prints one row per (layout, concurrency) with output tok/s, ITL, TTFT p50 and request p95 of both tags and the
after/before ratio, plus the after-tag's split-vs-tp4 ratio, and writes
``results/sweeps/<after>/analysis/compare_<before>.md`` / ``.csv``. Reads AIPerf's ``profile_export_aiperf.json``
only, so it runs anywhere the results are checked out (no pandas needed).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .config import RESULTS_ROOT, model_spec

METRICS = [  # (label, json key, field, scale, decimals)
    ("tok/s", "output_token_throughput", "avg", 1.0, 0),
    ("ITL ms", "inter_token_latency", "avg", 1.0, 2),
    ("TTFT p50 ms", "time_to_first_token", "p50", 1.0, 0),
    ("req p95 s", "request_latency", "p95", 1e-3, 2),
]


def load_tag(tag: str, short: str) -> dict[tuple[str, int], dict]:
    """Newest complete export per (layout, concurrency) under results/sweeps/<tag>/<short>/."""
    cells: dict[tuple[str, int], tuple[str, dict]] = {}
    for path in (RESULTS_ROOT / tag / short).glob("*/part_*/concurrency_*/profile_export_aiperf.json"):
        layout = path.parents[2].name
        level = int(path.parent.name.split("_")[1])
        part = path.parents[1].name
        if (layout, level) not in cells or part > cells[(layout, level)][0]:
            cells[(layout, level)] = (part, json.loads(path.read_text()))
    return {key: data for key, (_, data) in cells.items()}


def value(data: dict, key: str, field: str, scale: float) -> float | None:
    try:
        return data[key][field] * scale
    except (KeyError, TypeError):
        return None


def fmt(v: float | None, nd: int) -> str:
    return "-" if v is None else f"{v:,.{nd}f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--baseline-layout", default="tp4")
    args = parser.parse_args(argv)
    spec = model_spec(args.model)
    before, after = load_tag(args.before, spec.short), load_tag(args.after, spec.short)
    if not after:
        print(f"no cells under {RESULTS_ROOT / args.after / spec.short}")
        return 1
    layouts = sorted({k[0] for k in after} | {k[0] for k in before}, key=lambda s: (s != args.baseline_layout, s))
    levels = sorted({k[1] for k in after} | {k[1] for k in before})
    header = ["c", "layout"] + [f"{label} {tag}" for label, *_ in METRICS for tag in ("before", "after")] + \
             ["tok/s after/before", f"tok/s vs {args.baseline_layout} (after)", f"(before)"]
    rows = []
    for level in levels:
        base_after = after.get((args.baseline_layout, level))
        base_before = before.get((args.baseline_layout, level))
        for layout in layouts:
            a, b = after.get((layout, level)), before.get((layout, level))
            if a is None and b is None:
                continue
            row = [level, layout]
            for label, key, field, scale, nd in METRICS:
                row += [fmt(value(b, key, field, scale) if b else None, nd), fmt(value(a, key, field, scale) if a else None, nd)]
            ta = value(a, "output_token_throughput", "avg", 1.0) if a else None
            tb = value(b, "output_token_throughput", "avg", 1.0) if b else None
            row.append(fmt(ta / tb if ta and tb else None, 2))
            row.append(fmt(ta / value(base_after, "output_token_throughput", "avg", 1.0) if ta and base_after else None, 2))
            row.append(fmt(tb / value(base_before, "output_token_throughput", "avg", 1.0) if tb and base_before else None, 2))
            rows.append(row)
    out_dir = RESULTS_ROOT / args.after / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = [f"# {spec.model_id}: `{args.after}` (after) against `{args.before}` (before)", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    (out_dir / f"compare_{args.before}.md").write_text("\n".join(md) + "\n")
    with (out_dir / f"compare_{args.before}.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)] if rows else []
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))
    print(f"-> {out_dir / f'compare_{args.before}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
