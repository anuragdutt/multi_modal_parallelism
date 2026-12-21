"""Check saved Jamba logits against expanded, offloaded FP32 tensor parallelism."""

import json
import sys
from pathlib import Path

import torch

base = Path(sys.argv[1])
reference = torch.load(
    base / "jamba-offload.tp.pt", weights_only=True, map_location="cpu"
)
expected = json.loads((base / "jamba-offload.json").read_text())["tp"]["ids"]
comparisons = {}
for run in ("jamba-resident", "jamba-graphs"):
    if not (base / f"{run}.json").exists():
        continue
    metadata = json.loads((base / f"{run}.json").read_text())
    for layout in ("tp", "fixed", "rotated"):
        if layout not in metadata:
            continue
        name = f"{run}.{layout}"
        actual = torch.load(base / f"{name}.pt", weights_only=True, map_location="cpu")
        if actual.shape != reference.shape or not torch.isfinite(actual).all():
            raise ValueError(f"Invalid logits in {name}")
        equal = torch.tensor(metadata[layout]["ids"]) == torch.tensor(expected)
        matched = torch.ones_like(equal)
        matched[:, 1:] = equal[:, :-1].cumprod(1).bool()
        error = actual[matched].double() - reference[matched].double()
        comparisons[name] = {
            "same_tokens": bool(equal.all()),
            "elements": error.numel(),
            "rmse": error.square().mean().sqrt().item(),
            "max_abs": error.abs().max().item(),
        }
if not comparisons:
    raise ValueError("No Jamba results found")
summary = json.dumps(comparisons, indent=2)
print(summary)
(base / "cross-check.json").write_text(summary + "\n")
if not all(row["same_tokens"] and row["rmse"] < 1e-3 for row in comparisons.values()):
    raise SystemExit("An FP32 correctness comparison failed")
