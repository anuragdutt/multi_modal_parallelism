import torch
from transformers import MambaForCausalLM, MambaCache

device = torch.device("cuda:0")

model = MambaForCausalLM.from_pretrained(
    "state-spaces/mamba-130m-hf"
).to(device)

batch_size = 64
seq_len = 512

inputs = torch.randint(
    0,
    model.config.vocab_size,
    (batch_size, seq_len),
    device=device
)

# Forward WITH cache
outputs = model(input_ids=inputs, use_cache=True)

cache = outputs.cache_params
print(type(cache))        # MambaCache
print(cache)
