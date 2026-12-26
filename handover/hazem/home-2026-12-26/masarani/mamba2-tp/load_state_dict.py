import torch
from transformers import Mamba2ForCausalLM

device = "cuda:0"

# Load Mamba2 model
model = Mamba2ForCausalLM.from_pretrained(
    "mistralai/Mamba-Codestral-7B-v0.1",
    torch_dtype=torch.float32
).to(device)

state_dict = model.state_dict()

torch.save(state_dict, "model/state_dict.pt")

for key in state_dict:
    print(key, state_dict[key].shape, state_dict[key].dtype)