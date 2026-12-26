"""Kernel-level analysis of the Nsight Systems traces recorded by ``profiling.trace``.

Per trace (model, layout, batch size, mode) and per rank it reconstructs every decode step from the NVTX range
vLLM's worker emits around ``execute_model`` (``execute_context_<n>(<tokens>)_generation_<n>(<tokens>)``),
attaches kernels to steps through the CUDA runtime launch records (correlation ids; kernels of a CUDA graph
fall back to GPU order between matched launches), and reports:

* per decode step: GPU busy time (sum of kernel, memcpy and memset durations), span, idle gaps, kernel count;
* per kernel name and per kernel class (gemm, ssm, conv, collective, norm, elementwise, sampler, ...):
  launches and microseconds per step, share of the step;
* layout comparison (TP-4 against the split) per batch size and per rank (gate ranks and SSM ranks differ);
* fusion candidates: runs of consecutive small memory-bound kernels (elementwise, norm, copies) between the
  heavy anchors, aggregated by signature with the kernels before and after them;
* eager + layerwise-NVTX traces: kernels per module path, and the ordered kernel list of one representative layer.

    python -m profiling.analyze_trace --run-tag traces_v100 [--model mamba-2.8b]

Writes ``results/traces/<tag>/<model>/analysis/`` with ``report.md``, ``steps.csv``, ``kernels_per_step.csv``,
``classes.csv``, ``fusion_candidates.csv``, ``modules.csv`` (eager) and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT

TRACES_ROOT = REPO_ROOT / "results" / "traces"
STEP_RE = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
NVTX_RANGE_TYPES = (59, 60)  # push/pop and start/end ranges
SMALL_KERNEL_US = 50.0       # fusion candidates: consecutive kernels shorter than this ...
FUSABLE_CLASSES = {"elementwise", "norm", "memcpy", "memset", "sampler-prep"}  # ... of these classes
WARM_DECODE_STEPS = 2        # first decode steps of the profiled iteration are skipped in the aggregates

# first match wins
KERNEL_CLASSES: list[tuple[str, re.Pattern]] = [(name, re.compile(pattern)) for name, pattern in [
    ("collective", r"ncclDevKernel|ncclKernel|cross_device_reduce|AllReduce|allreduce|all_reduce|AllGather|ReduceScatter|all_to_all"),
    ("ssm", r"selective_scan|selective_state_update|_selective_|mamba|chunk_scan|chunk_state|state_passing|bmm_chunk|_chunk_cumsum|fused_recurrent|gated_delta|chunk_gated|recurrent_gated|ssd_|ssu"),
    ("conv", r"causal_conv1d|conv1d"),
    ("moe", r"fused_moe|moe_|grouped_topk|moe_align|topk_softmax|expert"),
    ("attention", r"attention|attn|flash|paged_|reshape_and_cache|kernel_unified"),
    ("gemm", r"gemm|Gemm|GEMM|cutlass|xmma|gemv|Cublas|cublas|splitK|wgmma|matmul|addmm|_mm_|sm70_|sm80_|sm90_|Kernel2|Volta|volta"),
    ("norm", r"rms_norm|rmsnorm|RMSNorm|layer_norm|layernorm|LayerNorm|norm_kernel|fused_add_rms|rms"),
    ("sampler", r"argmax|sample|multinomial|top_k|top_p|topk|TopK|radix|RadixSort|DeviceRadix|DeviceSegmented|softmax|Softmax|cumsum|exponential|logits|penalt"),
    ("elementwise", r"elementwise|vectorized|unrolled|silu|gelu|sigmoid|tanh|rsqrt|sqrt|exp|pow|mul|add|sub|div|copy|Copy|fill|Fill|cat|Cat|index|Index|gather|Gather|scatter|Scatter|where|clamp|masked|triu|arange|embedding|Embedding|rotary|rope|convert|cast|transpose|permute|zero|reduce|Reduce|cmp|eq|ne|lt|gt|bitwise|logical|unary|binary|lerp|cumsum|flip|roll|pad"),
]]


def classify(name: str) -> str:
    for cls, pattern in KERNEL_CLASSES:
        if pattern.search(name):
            return cls
    return "other"


def pid_of(global_id: int) -> int:
    return (int(global_id) >> 24) & 0xFFFFFF


def union_busy_us(starts: np.ndarray, ends: np.ndarray) -> float:
    """Length of the union of [start, end) intervals (ns in, us out); counts overlapping kernels once."""
    if len(starts) == 0:
        return 0.0
    order = np.argsort(starts)
    s, e = starts[order], ends[order]
    total, cur_s, cur_e = 0, s[0], e[0]
    for a, b in zip(s[1:], e[1:]):
        if a > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    total += cur_e - cur_s
    return total / 1e3


class Trace:
    """One nsys sqlite export: kernels (+ memcpy/memset) with step and module attribution."""

    def __init__(self, sqlite_path: Path, meta: dict):
        self.path = sqlite_path
        self.meta = meta
        con = sqlite3.connect(str(sqlite_path))
        tables = {row[0] for row in con.execute("select name from sqlite_master where type='table'")}
        strings = pd.read_sql("select id, value from StringIds", con).set_index("id")["value"]

        kern = pd.read_sql("select * from CUPTI_ACTIVITY_KIND_KERNEL", con)
        name_col = "demangledName" if "demangledName" in kern else "shortName"
        kern["name"] = kern[name_col].map(strings).fillna("?")
        kern["short"] = kern["shortName"].map(strings).fillna(kern["name"]) if "shortName" in kern else kern["name"]
        kern["kind"] = "kernel"
        for col in ("graphNodeId", "graphId", "registersPerThread", "staticSharedMemory", "dynamicSharedMemory",
                    "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"):
            if col not in kern:
                kern[col] = np.nan
        frames = [kern[["start", "end", "deviceId", "streamId", "correlationId", "globalPid", "name", "short", "kind",
                        "graphNodeId", "graphId", "registersPerThread", "staticSharedMemory", "dynamicSharedMemory",
                        "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"]]]
        for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
            if table in tables:
                mem = pd.read_sql(f"select start, end, deviceId, streamId, correlationId, globalPid, bytes from {table}", con)
                if len(mem):
                    mem["name"] = kind + " " + (mem["bytes"] / 1024).round(0).astype(int).astype(str) + " KiB"
                    mem["short"] = kind
                    mem["kind"] = kind
                    frames.append(mem.drop(columns=["bytes"]))
        ops = pd.concat(frames, ignore_index=True, sort=False)
        ops["dur_us"] = (ops["end"] - ops["start"]) / 1e3
        ops["pid"] = ops["globalPid"].map(pid_of)
        ops["rank"] = ops["deviceId"].astype(int)
        ops["cls"] = ops["short"].map(classify)
        ops.loc[ops["kind"] != "kernel", "cls"] = ops.loc[ops["kind"] != "kernel", "kind"]

        runtime = pd.read_sql("select start, end, globalTid, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME", con)
        runtime["api"] = runtime["nameId"].map(strings)
        runtime["pid"] = runtime["globalTid"].map(pid_of)

        if "NVTX_EVENTS" in tables:
            nvtx = pd.read_sql("select start, end, eventType, text, textId, globalTid from NVTX_EVENTS", con)
            nvtx["label"] = nvtx["text"].where(nvtx["text"].notna(), nvtx["textId"].map(strings))
            nvtx = nvtx[nvtx["eventType"].isin(NVTX_RANGE_TYPES) & nvtx["end"].notna()].copy()
            nvtx["pid"] = nvtx["globalTid"].map(pid_of)
        else:
            nvtx = pd.DataFrame(columns=["start", "end", "eventType", "label", "globalTid", "pid"])
        con.close()

        steps = nvtx[nvtx["label"].fillna("").str.match(STEP_RE)].copy()
        parsed = steps["label"].str.extract(STEP_RE).astype(int)
        steps["ctx_reqs"], steps["ctx_tokens"], steps["gen_reqs"], steps["gen_tokens"] = (
            parsed[0], parsed[1], parsed[2], parsed[3])
        steps["phase"] = np.where(steps["ctx_reqs"] > 0, "prefill", "decode")
        steps = steps.sort_values(["pid", "start"]).reset_index(drop=True)
        steps["step"] = steps.groupby("pid").cumcount()
        self.steps = steps
        modules = nvtx[~nvtx.index.isin(steps.index) & nvtx["label"].notna()].copy()
        self.modules = modules

        # launch -> step (runtime call start inside the step range on the same thread), kernel -> launch (pid, correlation)
        runtime = runtime.sort_values("start")
        runtime["step"] = np.nan
        runtime["module"] = None
        for pid, grp in steps.groupby("pid"):
            mask = runtime["pid"] == pid
            idx = np.searchsorted(grp["start"].to_numpy(), runtime.loc[mask, "start"].to_numpy(), side="right") - 1
            ok = idx >= 0
            ends = grp["end"].to_numpy()[np.clip(idx, 0, None)]
            inside = ok & (runtime.loc[mask, "start"].to_numpy() <= ends)
            vals = np.where(inside, grp["step"].to_numpy()[np.clip(idx, 0, None)], np.nan)
            runtime.loc[mask, "step"] = vals
        if len(modules):
            # innermost module range containing the launch: the latest-starting range that still encloses it
            for pid, grp in modules.groupby("pid"):
                grp = grp.sort_values("start")
                mask = runtime["pid"] == pid
                starts = grp["start"].to_numpy()
                launch_starts = runtime.loc[mask, "start"].to_numpy()
                labels = grp["label"].to_numpy()
                ends = grp["end"].to_numpy()
                chosen = np.array([None] * len(launch_starts), dtype=object)
                idx = np.searchsorted(starts, launch_starts, side="right") - 1
                for j, i in enumerate(idx):
                    while i >= 0 and ends[i] < launch_starts[j]:
                        i -= 1
                        if i < 0 or launch_starts[j] - starts[i] > 5e9:  # 5 s window; ranges are short
                            i = -1
                            break
                    chosen[j] = labels[i] if i >= 0 else None
                runtime.loc[mask, "module"] = chosen
        launches = runtime[["pid", "correlationId", "step", "module", "api"]]
        ops = ops.merge(launches, on=["pid", "correlationId"], how="left")
        # graph-launched kernels without their own runtime record: GPU order between matched launches
        ops = ops.sort_values(["rank", "start"]).reset_index(drop=True)
        ops["step"] = ops.groupby("rank")["step"].transform(lambda s: s.bfill())
        ops["matched"] = ops["api"].notna()
        self.ops = ops

    # ------------------------------------------------------------------ summaries
    def decode_ops(self) -> pd.DataFrame:
        decode_steps = self.steps[self.steps["phase"] == "decode"]
        if decode_steps.empty:
            return self.ops.iloc[0:0]
        keep = decode_steps.groupby("pid")["step"].apply(lambda s: sorted(s)[WARM_DECODE_STEPS:]).explode().dropna()
        keep_ids = set(keep.astype(int).tolist())
        return self.ops[self.ops["step"].isin(keep_ids)]

    def step_table(self) -> pd.DataFrame:
        rows = []
        for (rank, step), grp in self.ops.dropna(subset=["step"]).groupby(["rank", "step"]):
            meta = self.steps[self.steps["step"] == step].iloc[0] if (self.steps["step"] == step).any() else None
            busy = union_busy_us(grp["start"].to_numpy(), grp["end"].to_numpy())
            span = (grp["end"].max() - grp["start"].min()) / 1e3
            rows.append({"rank": int(rank), "step": int(step), "phase": meta["phase"] if meta is not None else "?",
                         "gen_tokens": int(meta["gen_tokens"]) if meta is not None else -1,
                         "n_ops": int(len(grp)), "n_kernels": int((grp["kind"] == "kernel").sum()),
                         "sum_us": float(grp["dur_us"].sum()), "busy_us": busy, "span_us": span,
                         "gap_us": max(span - busy, 0.0),
                         "collective_us": float(grp.loc[grp["cls"] == "collective", "dur_us"].sum()),
                         "n_graph_kernels": int(grp["graphNodeId"].notna().sum())})
        return pd.DataFrame(rows)

    def per_kernel(self) -> pd.DataFrame:
        ops = self.decode_ops()
        if ops.empty:
            return pd.DataFrame()
        n_steps = ops.groupby("rank")["step"].nunique()
        agg = ops.groupby(["rank", "cls", "short"]).agg(launches=("dur_us", "size"), total_us=("dur_us", "sum"),
                                                        mean_us=("dur_us", "mean"), max_us=("dur_us", "max")).reset_index()
        agg["steps"] = agg["rank"].map(n_steps)
        agg["launches_per_step"] = agg["launches"] / agg["steps"]
        agg["us_per_step"] = agg["total_us"] / agg["steps"]
        step_us = agg.groupby("rank")["us_per_step"].transform("sum")
        agg["share"] = agg["us_per_step"] / step_us
        return agg.sort_values(["rank", "us_per_step"], ascending=[True, False])

    def per_class(self) -> pd.DataFrame:
        kern = self.per_kernel()
        if kern.empty:
            return kern
        cls = kern.groupby(["rank", "cls"]).agg(launches_per_step=("launches_per_step", "sum"),
                                                 us_per_step=("us_per_step", "sum")).reset_index()
        cls["share"] = cls["us_per_step"] / cls.groupby("rank")["us_per_step"].transform("sum")
        return cls

    def fusion_candidates(self) -> pd.DataFrame:
        """Runs of consecutive small fusable ops inside decode steps, by signature, with their anchors."""
        ops = self.decode_ops()
        rows = []
        for (rank, step), grp in ops.groupby(["rank", "step"]):
            grp = grp.sort_values("start")
            names, classes, durs = grp["short"].tolist(), grp["cls"].tolist(), grp["dur_us"].tolist()
            i = 0
            while i < len(names):
                if classes[i] in FUSABLE_CLASSES and durs[i] < SMALL_KERNEL_US:
                    j = i
                    while j < len(names) and classes[j] in FUSABLE_CLASSES and durs[j] < SMALL_KERNEL_US:
                        j += 1
                    if j - i >= 2:
                        rows.append({"rank": int(rank), "step": int(step), "signature": " > ".join(names[i:j]),
                                     "n_ops": j - i, "us": float(sum(durs[i:j])),
                                     "before": names[i - 1] if i > 0 else "(step start)",
                                     "after": names[j] if j < len(names) else "(step end)"})
                    i = j
                else:
                    i += 1
        if not rows:
            return pd.DataFrame(columns=["rank", "signature", "before", "after", "n_ops", "runs_per_step", "us_per_step"])
        df = pd.DataFrame(rows)
        n_steps = ops.groupby("rank")["step"].nunique()
        agg = df.groupby(["rank", "signature", "before", "after", "n_ops"]).agg(runs=("us", "size"), us=("us", "sum")).reset_index()
        agg["runs_per_step"] = agg["runs"] / agg["rank"].map(n_steps)
        agg["us_per_step"] = agg["us"] / agg["rank"].map(n_steps)
        return agg.sort_values("us_per_step", ascending=False)

    def layer_segments(self, boundary_regex: str = r"fused_add_rms_norm|rms_norm_kernel") -> pd.DataFrame:
        """Split every decode step into layer segments at the pre-mixer norm kernel and summarise them per
        rank and segment parity. With role rotation, even and odd segments of a rank are the two roles, so the
        table shows how long the SSM-role layer and the gate-role layer take, how much of each is spent inside
        collectives (waiting for the peer included) and how many kernels each launches."""
        ops = self.decode_ops()
        rows = []
        pattern = re.compile(boundary_regex)
        for (rank, step), grp in ops.groupby(["rank", "step"]):
            grp = grp.sort_values("start").reset_index(drop=True)
            marks = [i for i, name in enumerate(grp["short"]) if pattern.search(str(name))]
            if len(marks) < 4:
                continue
            bounds = marks + [len(grp)]
            for seg_idx, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                seg = grp.iloc[a:b]
                if seg.empty:
                    continue
                span = (seg["end"].max() - seg["start"].min()) / 1e3
                rows.append({"rank": int(rank), "step": int(step), "segment": seg_idx, "parity": seg_idx % 2,
                             "span_us": span, "busy_us": float(seg["dur_us"].sum()),
                             "collective_us": float(seg.loc[seg["cls"] == "collective", "dur_us"].sum()),
                             "n_collectives": int((seg["cls"] == "collective").sum()), "n_ops": int(len(seg)),
                             "gemm_us": float(seg.loc[seg["cls"] == "gemm", "dur_us"].sum()),
                             "ssm_conv_us": float(seg.loc[seg["cls"].isin(["ssm", "conv"]), "dur_us"].sum())})
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        # the last segment holds the final norm + lm_head + sampler; keep the regular layers only
        last = df.groupby(["rank", "step"])["segment"].transform("max")
        df = df[df["segment"] < last]
        agg = df.groupby(["rank", "parity"]).agg(segments_per_step=("segment", lambda s: len(s) / df["step"].nunique()),
                                                 span_us=("span_us", "mean"), busy_us=("busy_us", "mean"),
                                                 collective_us=("collective_us", "mean"), n_collectives=("n_collectives", "mean"),
                                                 n_ops=("n_ops", "mean"), gemm_us=("gemm_us", "mean"),
                                                 ssm_conv_us=("ssm_conv_us", "mean")).reset_index()
        agg["non_collective_us"] = agg["busy_us"] - agg["collective_us"]
        return agg

    def module_table(self) -> pd.DataFrame:
        ops = self.decode_ops()
        if ops.empty or ops["module"].isna().all():
            return pd.DataFrame()
        n_steps = ops.groupby("rank")["step"].nunique()
        mod = ops.dropna(subset=["module"]).groupby(["rank", "module"]).agg(launches=("dur_us", "size"), total_us=("dur_us", "sum")).reset_index()
        mod["us_per_step"] = mod["total_us"] / mod["rank"].map(n_steps)
        mod["launches_per_step"] = mod["launches"] / mod["rank"].map(n_steps)
        # layer-agnostic path: backbone.layers.12.mixer.in_proj -> backbone.layers.*.mixer.in_proj
        mod["path"] = mod["module"].str.replace(r"\.(\d+)\.", ".*.", regex=True)
        return mod.sort_values(["rank", "us_per_step"], ascending=[True, False])

    def layer_listing(self, rank: int = 0, layer: int | None = None) -> pd.DataFrame:
        """Ordered kernels of one layer in one decode step (eager traces with module ranges)."""
        ops = self.decode_ops()
        ops = ops[(ops["rank"] == rank) & ops["module"].notna()]
        if ops.empty:
            return pd.DataFrame()
        step = sorted(ops["step"].unique())[0]
        ops = ops[ops["step"] == step].sort_values("start")
        layers = ops["module"].str.extract(r"\.(\d+)\.")[0].dropna().astype(int)
        if layers.empty:
            return pd.DataFrame()
        chosen = layer if layer is not None else int(layers.mode()[0])
        sel = ops[ops["module"].str.contains(rf"\.{chosen}\.", regex=True)]
        return sel[["module", "short", "cls", "dur_us", "gridX", "blockX", "registersPerThread"]]


def fmt(x, nd=1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{nd}f}"


def md_table(df: pd.DataFrame, cols: list[str], nd: dict | None = None) -> str:
    nd = nd or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)) and nd.get(c, 1) == 0 and not np.isnan(v):
                v = int(round(v))
            cells.append(fmt(v, nd.get(c, 1)) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def discover(run_tag: str, model: str | None) -> list[tuple[dict, Path]]:
    found = []
    for run_json in sorted((TRACES_ROOT / run_tag).glob("*/*/*/run.json")):
        meta = json.loads(run_json.read_text())
        if model and model not in (meta.get("model", ""), run_json.parents[2].name):
            continue
        sqlite = run_json.parent / "trace.sqlite"
        if sqlite.exists() and meta.get("returncode", 1) == 0:
            meta["short"] = run_json.parents[2].name
            found.append((meta, sqlite))
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-tag", default="traces_v100")
    parser.add_argument("--model", default=None, help="model id or short name; default: every model under the tag")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args(argv)
    cells = discover(args.run_tag, args.model)
    if not cells:
        print(f"no traces under {TRACES_ROOT / args.run_tag}")
        return 1
    by_model: dict[str, list] = {}
    for meta, sqlite in cells:
        by_model.setdefault(meta["short"], []).append((meta, sqlite))
    for short, items in by_model.items():
        out = TRACES_ROOT / args.run_tag / short / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        steps_all, kern_all, cls_all, fus_all, mod_all, seg_all, summary = [], [], [], [], [], [], []
        report = [f"# Decode kernel traces: {items[0][0]['model']} ({args.run_tag})", "",
                  "Per rank, decode steps of the profiled iteration (first "
                  f"{WARM_DECODE_STEPS} skipped). `busy` = union of kernel/memcpy/memset time per step, "
                  "`span` = first launch to last completion, `gap` = span - busy (GPU idle inside the step: launch "
                  "overhead or waiting on the peer). Collective kernels include the time they spin waiting for "
                  "the other rank, so a large `collective` share on one role means that role is the one waiting.", ""]
        for meta, sqlite in items:
            tag = f"{meta['layout']} B={meta['batch_size']} {meta['mode']}"
            print(f"   loading {tag}: {sqlite}", flush=True)
            tr = Trace(sqlite, meta)
            st = tr.step_table()
            st = st.assign(layout=meta["layout"], batch=meta["batch_size"], mode=meta["mode"])
            steps_all.append(st)
            kern = tr.per_kernel().assign(layout=meta["layout"], batch=meta["batch_size"], mode=meta["mode"])
            kern_all.append(kern)
            cls = tr.per_class().assign(layout=meta["layout"], batch=meta["batch_size"], mode=meta["mode"])
            cls_all.append(cls)
            fus = tr.fusion_candidates().assign(layout=meta["layout"], batch=meta["batch_size"], mode=meta["mode"])
            fus_all.append(fus)
            mod = tr.module_table()
            if not mod.empty:
                mod_all.append(mod.assign(layout=meta["layout"], batch=meta["batch_size"], mode=meta["mode"]))
            seg = tr.layer_segments()
            if not seg.empty:
                seg_all.append(seg.assign(layout=meta["layout"], batch=meta["batch_size"], mode=meta["mode"]))
            dec = st[st["phase"] == "decode"]
            dec = dec[dec["step"] >= dec["step"].min() + WARM_DECODE_STEPS] if len(dec) else dec
            per_rank = dec.groupby("rank").agg(steps=("step", "nunique"), busy_us=("busy_us", "mean"), span_us=("span_us", "mean"),
                                               gap_us=("gap_us", "mean"), kernels=("n_kernels", "mean"),
                                               collective_us=("collective_us", "mean"),
                                               graph_kernels=("n_graph_kernels", "mean")).reset_index()
            per_rank["rank"] = per_rank["rank"].astype(int)
            summary.append({"layout": meta["layout"], "batch": meta["batch_size"], "mode": meta["mode"],
                            "decode_steps": int(dec["step"].nunique()) if len(dec) else 0,
                            "matched_fraction": float(tr.ops["matched"].mean()) if len(tr.ops) else 0.0,
                            "per_rank": per_rank.to_dict(orient="records")})
            report += [f"## {tag}", "", f"trace `{sqlite.relative_to(REPO_ROOT)}`; nsys run {meta.get('duration_s')} s; "
                       f"{int(dec['step'].nunique()) if len(dec) else 0} decode steps analysed; "
                       f"{tr.ops['matched'].mean() * 100:.0f}% of GPU ops matched to a launch record, the rest "
                       "attributed by GPU order (graph nodes).", "",
                       "### per rank, mean per decode step", "",
                       md_table(per_rank, ["rank", "steps", "busy_us", "span_us", "gap_us", "kernels", "collective_us", "graph_kernels"],
                                {"steps": 0, "kernels": 0, "graph_kernels": 0}), "",
                       "### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step", ""]
            ranks = sorted(cls["rank"].unique()) if len(cls) else []
            show = [r for r in ranks if r in (0, 2)] or ranks[:1]
            for r in show:
                c = cls[cls["rank"] == r].sort_values("us_per_step", ascending=False)
                report += [f"rank {r}:", "", md_table(c, ["cls", "launches_per_step", "us_per_step", "share"], {"share": 3}), ""]
            k0 = kern[kern["rank"] == show[0]].head(args.top) if len(kern) else kern
            report += [f"### top {args.top} kernels, rank {show[0]}, per decode step", "",
                       md_table(k0, ["short", "cls", "launches_per_step", "us_per_step", "mean_us", "share"], {"share": 3}), ""]
            if not seg.empty:
                s0 = seg[seg["rank"].isin(show)].sort_values(["rank", "parity"])
                report += ["### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation", "",
                           md_table(s0, ["rank", "parity", "segments_per_step", "span_us", "busy_us", "non_collective_us", "collective_us", "n_collectives", "n_ops", "gemm_us", "ssm_conv_us"],
                                    {"segments_per_step": 0, "n_collectives": 1, "n_ops": 0}), ""]
            f0 = fus[fus["rank"] == show[0]].head(12) if len(fus) else fus
            if len(f0):
                report += ["### fusion candidates (runs of small memory-bound ops), rank " + str(show[0]), "",
                           md_table(f0, ["signature", "before", "after", "n_ops", "runs_per_step", "us_per_step"], {"n_ops": 0}), ""]
            if not mod.empty:
                m0 = mod[mod["rank"] == show[0]].groupby("path").agg(us_per_step=("us_per_step", "sum"),
                                                                       launches_per_step=("launches_per_step", "sum")).reset_index()
                m0 = m0.sort_values("us_per_step", ascending=False).head(args.top)
                report += ["### modules (eager trace), rank " + str(show[0]) + ", per decode step", "",
                           md_table(m0, ["path", "launches_per_step", "us_per_step"]), ""]
                listing = tr.layer_listing(show[0])
                if not listing.empty:
                    report += ["### one layer, kernels in order (eager trace)", "",
                               md_table(listing, ["module", "short", "cls", "dur_us", "gridX", "blockX", "registersPerThread"],
                                        {"gridX": 0, "blockX": 0, "registersPerThread": 0}), ""]
        # layout comparison per batch
        comp_rows = []
        for s in summary:
            for pr in s["per_rank"]:
                comp_rows.append({"batch": s["batch"], "mode": s["mode"], "layout": s["layout"], **pr})
        comp = pd.DataFrame(comp_rows)
        if len(comp):
            report.insert(3, "")
            lines = ["## layout comparison, mean per decode step (us)", ""]
            for (batch, mode), grp in comp.groupby(["batch", "mode"]):
                lines += [f"B={batch}, {mode}:", "",
                          md_table(grp.sort_values(["layout", "rank"]), ["layout", "rank", "busy_us", "span_us", "gap_us", "kernels", "collective_us"],
                                   {"kernels": 0}), ""]
            report[3:3] = lines
        (out / "report.md").write_text("\n".join(report))
        pd.concat(steps_all).to_csv(out / "steps.csv", index=False)
        pd.concat(kern_all).to_csv(out / "kernels_per_step.csv", index=False)
        pd.concat(cls_all).to_csv(out / "classes.csv", index=False)
        pd.concat(fus_all).to_csv(out / "fusion_candidates.csv", index=False)
        if mod_all:
            pd.concat(mod_all).to_csv(out / "modules.csv", index=False)
        if seg_all:
            pd.concat(seg_all).to_csv(out / "layer_segments.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        print(f"{short}: {len(items)} traces -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
