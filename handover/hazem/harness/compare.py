import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).parent


def metrics(actual, reference):
    actual, reference = actual.double(), reference.double()
    diff = actual - reference
    rmse = diff.square().mean().sqrt().item()
    return {
        "logits_rmse": rmse,
        "relative_rmse": rmse / reference.square().mean().sqrt().item(),
        "max_absolute_error": diff.abs().max().item(),
        "top_tokens_matched": int((actual.argmax(-1) == reference.argmax(-1)).sum()),
        "token_positions": reference.shape[0],
        "vocabulary_size": reference.shape[1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("layouts", nargs="+")
    args = parser.parse_args()
    eager = torch.load(ROOT / "tp4-eager.pt", weights_only=True)
    output = {
        "model": "ai21labs/Jamba-v0.1",
        "checkpoint_revision": "9efd11575ba791d9e3d25d4c8b670e78506b2df7",
        "dtype": "bfloat16",
        "hardware": "4 x NVIDIA RTX A6000",
        "method": "Full-vocabulary raw logits over three prompts with identical fixed continuations. Warm results use a second request with prefix caching enabled.",
        "prompt_lengths": list(map(len, eager["prompts"])),
        "fixed_continuation_token_ids": eager["continuations"],
        "reference_runs": {},
        "runs": {},
    }
    for name in args.layouts:
        reference_name = "tp4-graphs" if "graphs" in name else "tp4-eager"
        baseline = torch.load(ROOT / f"{reference_name}.pt", weights_only=True)
        actual = torch.load(ROOT / f"{name}.pt", weights_only=True)
        output["reference_runs"][reference_name] = {
            "cached_tokens": {stage: values["cache_hits"] for stage, values in baseline["passes"].items()},
            "warm_vs_cold": metrics(baseline["passes"]["warm"]["logits"], baseline["passes"]["cold"]["logits"]),
        }
        assert baseline["prompts"] == actual["prompts"]
        assert baseline["continuations"] == actual["continuations"]
        output["runs"][name] = {"reference": reference_name}
        if "cache_layout" in actual:
            output["runs"][name]["cache_layout"] = actual["cache_layout"]
        for stage in ("cold", "warm"):
            ref = baseline["passes"][stage]
            run = actual["passes"][stage]
            assert ref["logits"].shape == run["logits"].shape == (18, 65536)
            output["runs"][name][stage] = dict(
                **metrics(run["logits"], ref["logits"]), cached_tokens=run["cache_hits"]
            )
        output["runs"][name]["warm_vs_cold"] = metrics(
            actual["passes"]["warm"]["logits"], actual["passes"]["cold"]["logits"]
        )
    report_path = Path("/mnt/data/jamba-sg-validation.json")
    report_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
