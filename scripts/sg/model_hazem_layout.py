#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-layer time model of Hazem's Dec-2026 SG layout (hazem/switch-ssm-gate) from our measured primitives.

Inputs: results/sg/microbench_layer_{default,p2psys}.json (scripts/sg/microbench_layer.py, guppy 2026-11-01).
Layout modelled (docs/hazem_code_map.md section 1.3): gate ranks hold the z-half of in_proj (M-way) and an out_proj
shard; SSM ranks hold the x-half (N-way), conv, x_proj (+ all-reduce inside the SSM group), dt_proj, scan with z=None
and an out_proj shard; one TP-wide all_to_all_single swaps silu(z) and y per channel shard; both roles multiply and
all-reduce out_proj inside their role group. Compared against stock TP of the same world size.

Validity: graph-replayed DECODE steps (the measured primitives ran inside CUDA graphs through vLLM's communicators),
plus an approximate 1024-token prefill row. Corrections from the second-pass performance audit
(handover/hazem/analysis/pass2_agent6_perf_anatomy.md section 4.3) are applied where no new measurement is needed:
  * the half-width product uses max(launch floor, mul[I]/2) instead of mul[I]/2;
  * the two transpose-copies per role per block are added, estimated as an elementwise pass of the same size;
  * the gate rank's idle time and the per-rank weight bytes are reported as separate columns.
Still approximate: the all-to-all is represented by the measured one-directional pairwise send `send_c2` of an
[I/2, T] slice (2+2) or twice that (1+1); the real op is bidirectional on the 4-rank communicator (unmeasured key
a2a_tp4_pair). The output copy, dt-bias cast and Falcon norms are omitted on both sides (they cancel in ratios).
"""
import json

LAUNCH_FLOOR_US = 1.3


def load(t):
    return json.load(open(f"results/sg/microbench_layer_{t}.json"))


def v(x):
    return x if isinstance(x, (int, float)) else float("nan")


def weight_bytes(H, I, N, R, K, role_in, role_out, ssm_side):
    """bf16 weights per rank per layer. role_in: shard factor of the in_proj half this rank holds;
    role_out: shard factor of out_proj; ssm_side: whether conv/x_proj/dt_proj/A/D are held (SSM role, shard N)."""
    b = (I // role_in) * H * 2 + H * (I // role_out) * 2 + H * 2  # in_proj half shard, out_proj shard, out_proj bias
    if ssm_side:
        w = I // ssm_side
        b += w * K * 2 + w * 2 + (R + 2 * N) * w * 2 + w * R * 2 + w * 2 + w * N * 4 + w * 2  # conv(+b), x_proj, dt_proj(+b), A fp32, D
    return b


def tp_weight_bytes(H, I, N, R, K, k):
    return (2 * I * H * 2 + I * K * 2 + I * 2 + (R + 2 * N) * I * 2 + I * R * 2 + I * 2 + I * N * 4 + I * 2 + H * I * 2) // k + H * 2


rows = []
for cfg in ("default", "p2psys"):
    r = load(cfg)
    T = str(r["meta"]["prefill_T"])
    for name in ("mamba-2.8b", "falcon-mamba-7b"):
        m = r["models"][name]["shape"]
        H, I, N, Rk, K = m["d_model"], m["d_inner"], m["d_state"], m["dt_rank"], m["conv"]
        Rr = Rk + 2 * N
        P = r["models"][name]["primitives"]
        c4, c2 = I // 4, I // 2
        for B in ("1", "8", "32", "128", "256", T):
            prefill = B == T
            g, c, silu = P[B]["gemm"], P[B]["coll"], P[B]["silu"]
            mulI = v(P[B]["mul"][str(I)])
            ew_half = max(LAUNCH_FLOOR_US, mulI / 2)   # elementwise pass over [I/2, B]
            ew_full = max(LAUNCH_FLOOR_US, mulI)       # elementwise pass over [I, B]
            if prefill:
                conv = lambda w: v(P[B]["conv_prefill"][str(w)])
                scan = lambda w, z: v(P[B]["scan_prefill"][f"{w}:{'z' if z else 'noz'}"])
                copies_scan_tp, copies_scan_sg = 5 * ew_half, 4 * ew_half   # .contiguous() copies in selective_scan_fn (stock copies z too)
            else:
                conv = lambda w: v(P[B]["conv_update"][str(w)])
                scan = lambda w, z: v(P[B]["scan_update"][f"{w}:{'z' if z else 'noz'}"])
                copies_scan_tp = copies_scan_sg = 0.0
            # stock TP-4 rank
            tp4 = v(g[f"{H}x{2*c4}"]) + conv(c4) + v(g[f"{c4}x{Rr}"]) + v(c["ar4_small"]) + v(g[f"{Rk}x{c4}"]) + scan(c4, True) + v(g[f"{c4}x{H}"]) + v(c["ar4_big"]) + copies_scan_tp
            # Hazem 2+2
            a2a = v(c["send_c2"])
            ssm22_pre = v(g[f"{H}x{c2}"]) + conv(c2) + v(g[f"{c2}x{Rr}"]) + v(c["ar2_small"]) + v(g[f"{Rk}x{c2}"]) + scan(c2, False) + ew_half + copies_scan_sg  # chain before the exchange (+1 transpose/pad)
            gate22_pre = v(g[f"{H}x{c2}"]) + v(silu[str(c2)]) + ew_half                                                                                   # in_proj_z + silu + transpose
            post22 = ew_half + ew_half + v(g[f"{c2}x{H}"]) + v(c["ar2_big"])                                                                                  # product + transpose + out_proj shard + role reduce
            h22 = max(ssm22_pre, gate22_pre) + a2a + post22
            idle22 = max(0.0, ssm22_pre - gate22_pre)
            # stock TP-2 rank
            tp2 = v(g[f"{H}x{I}"]) + conv(c2) + v(g[f"{c2}x{Rr}"]) + v(c["ar2_small"]) + v(g[f"{Rk}x{c2}"]) + scan(c2, True) + v(g[f"{c2}x{H}"]) + v(c["ar2_big"]) + copies_scan_tp
            # Hazem 1+1 (no role groups: no reductions)
            a2a1 = 2 * v(c["send_c2"])
            ssm11_pre = v(g[f"{H}x{I}"]) + conv(I) + v(g[f"{I}x{Rr}"]) + v(g[f"{Rk}x{I}"]) + scan(I, False) + ew_full + copies_scan_sg
            gate11_pre = v(g[f"{H}x{I}"]) + v(silu[str(I)]) + ew_full
            post11 = ew_full + ew_full + v(g[f"{I}x{H}"])
            h11 = max(ssm11_pre, gate11_pre) + a2a1 + post11
            idle11 = max(0.0, ssm11_pre - gate11_pre)
            wb = dict(tp4=tp_weight_bytes(H, I, N, Rk, K, 4) / 1e6, ssm22=weight_bytes(H, I, N, Rk, K, 2, 2, 2) / 1e6, gate22=weight_bytes(H, I, N, Rk, K, 2, 2, 0) / 1e6,
                      tp2=tp_weight_bytes(H, I, N, Rk, K, 2) / 1e6, ssm11=weight_bytes(H, I, N, Rk, K, 1, 1, 1) / 1e6, gate11=weight_bytes(H, I, N, Rk, K, 1, 1, 0) / 1e6)
            rows.append((cfg, name, ("prefill " + T) if prefill else B, tp4, h22, idle22, tp2, h11, idle11, wb))

print("| NCCL | model | B | TP-4 us | Hazem 2+2 us | ratio | gate idle us | TP-2 us | Hazem 1+1 us | ratio | gate idle us |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for cfg, name, B, tp4, h22, idle22, tp2, h11, idle11, wb in rows:
    print(f"| {cfg} | {name} | {B} | {tp4:.0f} | {h22:.0f} | {h22/tp4:.2f} | {idle22:.0f} | {tp2:.0f} | {h11:.0f} | {h11/tp2:.2f} | {idle11:.0f} |")
print()
print("Weight bytes per rank per layer (MB, bf16 weights, A fp32): "
      + "; ".join(f"{name}: TP-4 {wb['tp4']:.1f}, 2+2 SSM {wb['ssm22']:.1f} / gate {wb['gate22']:.1f}, TP-2 {wb['tp2']:.1f}, 1+1 SSM {wb['ssm11']:.1f} / gate {wb['gate11']:.1f}"
                  for cfg, name, B, *_, wb in rows if cfg == "default" and B == "1"))
