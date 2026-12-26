import torch
from transformers import AutoModelForCausalLM

# 1. Choose and load the model
model_name = "state-spaces/mamba-2.8b-hf"  
model = AutoModelForCausalLM.from_pretrained(model_name)

# print(model)
# for layer in model.backbone.layers:
#     print(f"Layer: {layer}")

# 2. Generate random input
# Assume the model expects input_ids (tokenized text)
batch_size = 2
seq_length = 128
input_ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_length))

# 3. Run one forward pass
outputs = model(input_ids=input_ids)

print(f"Outputs: {outputs.logistics}")
