import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.logprobs import FlatLogprobs

ROOT = Path(__file__).parent
MODEL = Path("/tmp/huggingface/hub/models--ai21labs--Jamba-v0.1/snapshots/9efd11575ba791d9e3d25d4c8b670e78506b2df7")
VOCAB_SIZE = 65536


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts = [
        "The capital of Germany is",
        "In the morning, the river",
        ("Patterns in language reveal connections between sounds and meaning. " * 220)
        + "The main idea of this passage is",
    ]
    prompts = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    continuations = [
        tokenizer.encode(text, add_special_tokens=False)[:6]
        for text in (
            " Berlin. It is the largest city",
            " was still and the sky was clear",
            " that language is a rich system",
        )
    ]
    print("Prompt lengths", [len(p) for p in prompts], "continuations", continuations, flush=True)
    split_config = {}
    if args.split:
        split_config = {
            "enable_sg_parallel": True,
            "tensor_parallel_gate_size": 2,
            "tensor_parallel_ssm_size": 2,
        }
    llm = LLM(
        str(args.model),
        dtype="bfloat16",
        tensor_parallel_size=4,
        distributed_executor_backend="mp",
        worker_extension_cls="jamba_cache_inspector.CacheInspector",
        enforce_eager=not args.graphs,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4]} if args.graphs else None,
        gpu_memory_utilization=0.84,
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        async_scheduling=False,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        skip_tokenizer_init=True,
        logprobs_mode="raw_logits",
        max_logprobs=-1,
        logits_processors=["fixed_continuation:FixedContinuation"],
        **split_config,
    )
    cache_layout = []
    for rank, counts in enumerate(llm.collective_rpc("jamba_cache_layout")):
        assert counts["attention_layers"] == 4
        assert counts["mamba_layers"] == (0 if args.split and rank < 2 else 28)
        cache_layout.append({"rank": rank, **counts})
    print("Cache layout", cache_layout, flush=True)
    params = [
        SamplingParams(
            temperature=0.0,
            max_tokens=len(tokens),
            logprobs=-1,
            flat_logprobs=True,
            ignore_eos=True,
            detokenize=False,
            extra_args={"continuation": tokens},
        )
        for tokens in continuations
    ]
    output = {}
    for label in ("cold", "warm"):
        results = llm.generate(
            [{"prompt_token_ids": tokens} for tokens in prompts], params, use_tqdm=False
        )
        logits = []
        cache_hits = []
        for request, prompt, continuation in zip(results, prompts, continuations, strict=True):
            assert list(request.prompt_token_ids) == prompt
            cache_hits.append(request.num_cached_tokens)
            sample = request.outputs[0]
            assert list(sample.token_ids) == continuation, (sample.token_ids, continuation)
            assert isinstance(sample.logprobs, FlatLogprobs)
            raw = sample.logprobs
            assert len(raw) == len(continuation)
            for start, end in zip(raw.start_indices, raw.end_indices, strict=True):
                indices = raw.token_ids[start:end]
                assert len(set(indices)) == VOCAB_SIZE
                row = torch.empty(VOCAB_SIZE, dtype=torch.float32)
                row[torch.tensor(indices)] = torch.tensor(raw.logprobs[start:end])
                assert torch.isfinite(row).all()
                logits.append(row)
        output[label] = {"logits": torch.stack(logits), "cache_hits": cache_hits}
        print(label, "cached tokens", cache_hits, flush=True)
    assert output["warm"]["cache_hits"][-1] > 0
    path = ROOT / f"{args.label}.pt"
    torch.save({"passes": output, "prompts": prompts, "continuations": continuations, "cache_layout": cache_layout}, path)
    print(f"Saved logits to {path}", flush=True)


if __name__ == "__main__":
    main()
