# pip install accelerate

import torch
from transformers import AutoTokenizer
from model.configuration_falcon_mamba import FalconMambaConfig
from model.modeling_falcon_mamba import FalconMambaForCausalLM


# 1️⃣ Load configuration
config = FalconMambaConfig.from_pretrained("tiiuae/falcon-mamba-7b")
print("config.vocab_size: ", config.vocab_size)

# 👉 You can modify config here
# Example:
# config.intermediate_size = config.intermediate_size // 2
# config.hidden_size = 1024

# 2️⃣ Create model using config
model = FalconMambaForCausalLM(config)

# 3️⃣ Load pretrained weights
model.load_state_dict(
    FalconMambaForCausalLM.from_pretrained(
        "tiiuae/falcon-mamba-7b"
    ).state_dict()
)

# 4️⃣ Move to device
device = torch.device("cuda:0")
model.to(device)
model.eval()

# 5️⃣ Tokenizer
tokenizer = AutoTokenizer.from_pretrained("tiiuae/falcon-mamba-7b")

# 6️⃣ Run inference
input_text = "Question: How many hours in one day? Answer: "
inputs = tokenizer(input_text, return_tensors="pt")

input_ids = inputs["input_ids"].to(device)

with torch.no_grad():
    outputs = model.generate(input_ids, max_new_tokens=50)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
