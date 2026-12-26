import os
import torch
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM


def setup_distributed():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    return rank, world_size, device


def main():
    rank, world_size, device = setup_distributed()

    model_name = "tiiuae/falcon-mamba-7b"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # ✅ Fix padding issue
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16
    ).to(device)

    model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()

    input_text = "Question: How many hours in one day? Answer: "

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding=True
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=50
        )

    # ✅ Only print from rank 0
    if rank == 0:
        print(tokenizer.decode(outputs[0], skip_special_tokens=True))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()