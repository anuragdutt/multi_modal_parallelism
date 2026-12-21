"""Run the user's Mamba TP model and compare cached logits with vLLM."""

import json
import os
import sys
from pathlib import Path

import torch

tp_dir = Path(os.getenv("MAMBA_TP", "/root/mamba-tp"))
hf_dir = os.environ["MAMBA"]
results = Path(os.environ["RESULTS"])


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def run_transformers():
    import torch.distributed as dist
    from transformers import AutoConfig

    # The user's module opens log/tp.log relative to the current directory.
    (results / "log").mkdir(exist_ok=True)
    os.chdir(results)
    sys.path.insert(0, str(tp_dir))
    from run_cache import MambaForCausalLM, calc_intermediate_sizes, split_state_dict

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    config = AutoConfig.from_pretrained(hf_dir)
    config.rank = rank
    config.world_size = dist.get_world_size()
    config.local_intermediate_size = calc_intermediate_sizes(
        config.intermediate_size, config.world_size
    )[rank]
    model = MambaForCausalLM(config).eval().cuda()
    data = torch.load(
        tp_dir / "model/state_dict.pt", map_location="cpu", mmap=True, weights_only=True
    )
    model.load_state_dict(split_state_dict(data, rank, config.world_size))
    ids = read(tp_dir / "input/input_ids.pt").cuda()
    cache = None
    rows = []
    with torch.no_grad():
        for step in range(4):
            out = model(
                ids,
                use_cache=True,
                cache_params=cache,
                return_dict=True,
                counter=step,
                logits_to_keep=1,
            )
            rows.append(out.logits[:, -1].cpu())
            cache = out.cache_params
            ids = out.logits[:, -1:].argmax(-1)
    if not rank:
        torch.save(torch.stack(rows, dim=1), results / "transformers.pt")
    dist.destroy_process_group()


def run_vllm(layout):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmarks"))
    from benchmark_mamba_sg import _logits

    from vllm import LLM, SamplingParams

    kwargs = {}
    if layout == "rotated":
        kwargs.update(
            enable_sg_parallel=True,
            tensor_parallel_gate_size=2,
            tensor_parallel_ssm_size=2,
            sg_rotate_roles=True,
        )
    llm = LLM(
        hf_dir,
        tensor_parallel_size=4,
        distributed_executor_backend="mp",
        dtype="float32",
        max_model_len=256,
        max_num_batched_tokens=256,
        kv_cache_memory_bytes=512 * 1024**2,
        max_num_seqs=2,
        enforce_eager=True,
        async_scheduling=False,
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        logprobs_mode="raw_logits",
        max_logprobs=-1,
        **kwargs,
    )
    requests = [
        {"prompt_token_ids": row}
        for row in read(tp_dir / "input/input_ids.pt").tolist()
    ]
    sampling = SamplingParams(
        max_tokens=4,
        ignore_eos=True,
        detokenize=False,
        temperature=0,
        logprobs=-1,
        flat_logprobs=True,
    )
    out = llm.generate(requests, sampling, use_tqdm=False)
    torch.save(
        _logits(out, llm.llm_engine.model_config.get_vocab_size()),
        results / f"vllm-{layout}.pt",
    )


def compare():
    reference = read(results / "transformers.pt")
    report = {
        "input_shape": list(read(tp_dir / "input/input_ids.pt").shape),
        "ids": reference.argmax(-1).tolist(),
    }
    for layout in ["tp", "rotated"]:
        logits = read(results / f"vllm-{layout}.pt")
        if not torch.equal(logits.argmax(-1), reference.argmax(-1)):
            raise ValueError(f"Greedy tokens differed for {layout}")
        delta = (logits - reference).double()
        report[layout] = {
            "elements": delta.numel(),
            "rmse": delta.square().mean().sqrt().item(),
            "max_abs": delta.abs().max().item(),
            "rmse_by_token": delta.square().mean((0, 2)).sqrt().tolist(),
        }
    text = json.dumps(report, indent=2)
    print(text)
    (results / "mamba-reference.json").write_text(text + "\n")
    if any(report[layout]["rmse"] > 1e-3 for layout in ("tp", "rotated")):
        raise SystemExit("Logit check failed")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "transformers":
        run_transformers()
    elif mode == "compare":
        compare()
    elif mode in ["tp", "rotated"]:
        run_vllm(mode)
