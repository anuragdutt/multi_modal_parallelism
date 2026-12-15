#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-layer time model of Hazem's Dec-2026 SG layout (hazem/switch-ssm-gate) from our measured primitives.

Uses results/sg/microbench_layer_{default,p2psys}.json (scripts/sg/microbench_layer.py, guppy 2026-11-01).
Layout modelled (see docs/hazem_handover.md 5.A): gate ranks hold the z-half of in_proj (M-way) and an out_proj
shard; SSM ranks hold the x-half (N-way), conv, x_proj (+ all-reduce inside the SSM group), dt_proj, scan with
z=None, an out_proj shard; one TP-wide all-to-all exchanges silu(z) and y per channel shard (approximated here by
the measured pairwise send of a [I/2, T] slice); both roles multiply and reduce out_proj inside their role group.
Compared against stock TP of the same world size. Decode only; worst role + its collectives, serialized.
"""
import json, sys

def load(t):
    return json.load(open(f"results/sg/microbench_layer_{t}.json"))

def v(x):
    return x if isinstance(x, (int, float)) else float("nan")

rows = []
for cfg in ("default", "p2psys"):
    r = load(cfg)
    for name in ("mamba-2.8b", "falcon-mamba-7b"):
        m = r["models"][name]["shape"]; H, I, N, Rk = m["d_model"], m["d_inner"], m["d_state"], m["dt_rank"]; Rr = Rk + 2 * N
        P = r["models"][name]["primitives"]; c4, c2 = I // 4, I // 2
        for B in ("1", "8", "32", "128", "256"):
            g, c, sc, cv = P[B]["gemm"], P[B]["coll"], P[B]["scan_update"], P[B]["conv_update"]
            mul, silu = v(P[B]["mul"][str(I)]), P[B]["silu"]
            tp4 = v(g[f"{H}x{2*c4}"]) + v(cv[str(c4)]) + v(g[f"{c4}x{Rr}"]) + v(c["ar4_small"]) + v(g[f"{Rk}x{c4}"]) + v(sc[f"{c4}:z"]) + v(g[f"{c4}x{H}"]) + v(c["ar4_big"])
            a2a = v(c["send_c2"])
            ssm22 = v(g[f"{H}x{c2}"]) + v(cv[str(c2)]) + v(g[f"{c2}x{Rr}"]) + v(c["ar2_small"]) + v(g[f"{Rk}x{c2}"]) + v(sc[f"{c2}:noz"]) + a2a + mul / 2 + v(g[f"{c2}x{H}"]) + v(c["ar2_big"])
            gate22 = v(g[f"{H}x{c2}"]) + v(silu[str(c2)]) + a2a + mul / 2 + v(g[f"{c2}x{H}"]) + v(c["ar2_big"])
            tp2 = v(g[f"{H}x{I}"]) + v(cv[str(c2)]) + v(g[f"{c2}x{Rr}"]) + v(c["ar2_small"]) + v(g[f"{Rk}x{c2}"]) + v(sc[f"{c2}:z"]) + v(g[f"{c2}x{H}"]) + v(c["ar2_big"])
            a2a1 = 2 * v(c["send_c2"])
            ssm11 = v(g[f"{H}x{I}"]) + v(cv[str(I)]) + v(g[f"{I}x{Rr}"]) + v(g[f"{Rk}x{I}"]) + v(sc[f"{I}:noz"]) + a2a1 + mul + v(g[f"{I}x{H}"])
            gate11 = v(g[f"{H}x{I}"]) + v(silu[str(I)]) + a2a1 + mul + v(g[f"{I}x{H}"])
            rows.append((cfg, name, int(B), tp4, max(ssm22, gate22), tp2, max(ssm11, gate11)))

print("| NCCL | model | B | TP-4 us | Hazem 2+2 us | ratio | TP-2 us | Hazem 1+1 us | ratio |")
print("|---|---|---|---|---|---|---|---|---|")
for cfg, name, B, tp4, h22, tp2, h11 in rows:
    print(f"| {cfg} | {name} | {B} | {tp4:.0f} | {h22:.0f} | {h22/tp4:.2f} | {tp2:.0f} | {h11:.0f} | {h11/tp2:.2f} |")
