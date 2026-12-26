import torch
import pickle
from transformers import AutoModelForCausalLM

# 1. Choose and load the model
model_name = "state-spaces/mamba-2.8b-hf"  
model = AutoModelForCausalLM.from_pretrained(model_name)

# 2. Generate random input
# Assume the model expects input_ids (tokenized text)
batch_size = 8
seq_length = 64
input_ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_length))

# 3. Save input_ids tensor to a pickle file
with open("../data/input_ids.pkl", "wb") as f:
    pickle.dump(input_ids, f)

print("✅ input_ids saved to input_ids.pkl")