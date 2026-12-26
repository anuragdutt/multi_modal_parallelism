from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# === Choose one of the repo names below ===
# model_name = "state-spaces/mamba-130m-hf"
model_name = "state-spaces/mamba-2.8b-hf"
# model_name = "tiiuae/falcon-mamba-7b"

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def ask(question: str):
    prompt = question.strip()
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=50)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

print(ask("How many hours in a day?"))
