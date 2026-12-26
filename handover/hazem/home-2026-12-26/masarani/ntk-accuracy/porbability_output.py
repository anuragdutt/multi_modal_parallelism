import torch
import pickle
import argparse
from transformers import AutoModel

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark inference script with resume support")

    parser.add_argument("--checkpoint", type=str, default="checkpoint.pkl",
                        help="Path to checkpoint pickle file")
    parser.add_argument("--outputs", type=str, default="outputs.pkl",
                        help="Path to output pickle file")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.pkl",
                        help="Path to tokenizer pickle file")
    parser.add_argument("--dtype", type=str, default="float32",
                        help="Data type to use (e.g., float32, float16)")

    return parser.parse_args()


with open("output_embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)  # shape: [batch_size, seq_len, hidden_size]



model = AutoModel.from_pretrained("state-spaces/mamba-2.8b-hf").eval()
lm_head = model.get_output_embeddings()  # Linear layer to vocab

with torch.no_grad():
    logits = lm_head(embeddings)  # shape: [batch_size, seq_len, vocab_size]

probs = torch.softmax(logits, dim=-1)  # dim=-1 is vocab dimension
