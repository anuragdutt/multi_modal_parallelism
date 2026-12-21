"""Convert the local Mamba TP state dict to a vLLM checkpoint."""

import argparse
from pathlib import Path
from shutil import copyfile

import torch
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dict", type=Path, default="/root/mamba-tp/model/state_dict.pt"
    )
    parser.add_argument(
        "--metadata", type=Path, required=True, help="Matching HF model directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    state = torch.load(
        args.state_dict, mmap=True, map_location="cpu", weights_only=True
    )
    if not torch.equal(state["lm_head.weight"], state["backbone.embeddings.weight"]):
        raise ValueError("Expected a tied language model head.")
    del state["lm_head.weight"]
    args.output.mkdir(parents=True, exist_ok=False)
    for filename in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        copyfile(args.metadata / filename, args.output / filename)
    save_file(state, args.output / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    main()
