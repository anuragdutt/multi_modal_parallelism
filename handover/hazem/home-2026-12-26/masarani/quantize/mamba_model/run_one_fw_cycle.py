import pickle
from transformers import AutoModelForCausalLM
import torch

# 1. Choose and load the model
model_name = "state-spaces/mamba-2.8b-hf"  
device = torch.device("cuda:0")
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

# 2. Generate random input
# Assume the model expects input_ids (tokenized text)
batch_size = 2
seq_length = 64
input_ids = None
with open("../data/input_ids.pkl", "rb") as f:
    # input_ids , output_org = pickle.load(f)
    input_ids = pickle.load(f)

input_ids = input_ids.to(device)

# 3. Run one forward pass
outputs = model(input_ids=input_ids)

# 4. Save output tensor to a pickle file
with open("../data/output_org.pkl", "wb") as f:
    pickle.dump(outputs, f)

# 5. Compare output tensors

# close_mat = torch.isclose(outputs.logits, output_org.logits, rtol=1e-2)
# ratio = close_mat.sum() / close_mat.numel()