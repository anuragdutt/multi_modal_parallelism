import torch
from transformers import Mamba2ForCausalLM

device = "cuda:3"

# Load Mamba2 model
model = Mamba2ForCausalLM.from_pretrained(
    "mistralai/Mamba-Codestral-7B-v0.1",
    torch_dtype=torch.float32
).to(device)


num_cycles = 1

inp = torch.load("input/input_ids.pt").to(device)
batch_size, seq_len = inp.shape

with torch.no_grad():
    for i in range(num_cycles):
        # Forward pass
        out = model(inp)

        torch.save(out.logits, f"results/orig_{batch_size}_{seq_len}_{i}.pt")

        print(f"successfully saved at results/orig_{batch_size}_{seq_len}_{i}.pt")

        print(out.logits.shape)