import os
import argparse
import torch
import csv
import pickle as pkl
from pathlib import Path

from inference_server import OOMException
from mamba_server import server_factory
from time import perf_counter

# Parameters

# Will override below block of parameters
# BENCHMARK_INPUT_FILE = "mamba_results/max_batches_40G.csv"
BENCHMARK_INPUT_FILE = None

# TODO: Modify according to new benchmark inputs
# List of (method, n_gpus, batch_size, seq_len, embedding_size, dtype, comm_dtype) tuples
BENCHMARK_INPUTS = [("TP", 2, 2, 512, 2560, torch.float32, torch.float32)]
TOKENIZER_FILE = "tokenizer.pkl"
SANITY_CHECK_FILE = "sample_4.64.2560.float32.pkl"
SKIP_EXISTING = True
SKIP_SANITY_CHECK = True # False
RUNS_PER_INPUT = 1

# INTERNAL PARAMS
CSV_COLUMNS = [
  "timestamp", "method", "n_gpus", "batch_size", "seq_len",
  "embedding_size", "dtype", "comm_dtype", "time"
]
# Uniquely identify each run
KEY = ["method", "n_gpus", "batch_size", "seq_len", "embedding_size", "dtype", "comm_dtype"]

CHECKPOINT_FILE = "checkpoint.pkl"
OUTPUTS_FILE = "outputs.pkl"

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

def save_checkpoint(index):
    """Save the current index to checkpoint file."""
    with open(CHECKPOINT_FILE, "wb") as f:
        pkl.dump(index, f)

def load_checkpoint():
    """Load the last processed index, or start from -1 if none."""
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            return pkl.load(f)
    return -1

def append_output(new_output):
  """Append a tensor [2, 1, 2560] to a growing [N, 2, 1, 2560] tensor in the pickle file."""

  if os.path.exists(OUTPUTS_FILE):
      with open(OUTPUTS_FILE, "rb") as f:
          all_outputs = pkl.load(f)  # shape: [k, 2, 1, 2560]
      # ✅ Concatenate along dim=0 to make shape [k+1, 2, 1, 2560]
      all_outputs = torch.cat([all_outputs, new_output.unsqueeze(0)], dim=0)
  else:
      # ✅ Initialize the tensor with shape [1, 2, 1, 2560]
      all_outputs = new_output.unsqueeze(0)

  with open(OUTPUTS_FILE, "wb") as f:
      pkl.dump(all_outputs, f)

def load_tokenizer(file_path):
    with open(file_path, 'rb') as f:
        data = pkl.load(f)
        return data["input_ids"], data["output_ids"]

def ensure_output_file(path: str):
  p = Path(path)
  os.makedirs(p.parent, exist_ok=True)
  if not p.exists():
    with p.open("w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
      writer.writeheader()

def load_existing_results(path: str):
  p = Path(path)
  if not p.exists():
    return list()
  df = pd.read_csv(p, usecols=KEY)
  return list(zip(*[df[col] for col in KEY]))

def append_result(path: str, row: dict):
  with open(path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    writer.writerow(row)
    f.flush()
    os.fsync(f.fileno())

def main():
  global BENCHMARK_INPUTS, CHECKPOINT_FILE, OUTPUTS_FILE, TOKENIZER_FILE
  args = parse_args()
  CHECKPOINT_FILE = args.checkpoint
  OUTPUTS_FILE = args.outputs
  TOKENIZER_FILE = args.tokenizer
  quantize_dtype = args.dtype

  print(f"Quantize dtype: {quantize_dtype}")
  
  # Load dataset and prepare one batch
  # tokenized_val = tokenize_and_prepare("wikitext", "wikitext-2-raw-v1")
  # val_loader = batch_data(tokenized_val, batch_size=BENCHMARK_INPUTS[0][2])
  input_ids, _ = load_tokenizer(TOKENIZER_FILE)

  # Override from file if path is provided
  if BENCHMARK_INPUT_FILE is not None:
    with open(BENCHMARK_INPUT_FILE, "r", newline="") as fp:
      reader = csv.DictReader(fp)

      BENCHMARK_INPUTS.clear()

      for row in reader:
        method = row["method"].strip()
        n_gpus = int(row["n_gpus"])
        seq_len = int(row["seq_len"])
        embedding_sz = int(row["embedding_size"])
        dtype = row["dtype"].strip()
        comm_dtype = row.get("comm_dtype", dtype).strip()
        max_batch = int(row["max_batch"])
        if max_batch == 0:
          continue

        BENCHMARK_INPUTS.append((method, n_gpus, max_batch, seq_len, embedding_sz, dtype, comm_dtype))

      if len(BENCHMARK_INPUTS) == 0:
        raise ValueError("Empty benchmark inputs found in the provided file (run find_max_batch with appropriate values).")

  for method, n_gpus, batch_size, seq_len, embedding_sz, dtype, comm_dtype in sorted(BENCHMARK_INPUTS):
    server = server_factory(method, n_gpus, quantize_dtype=quantize_dtype)
    server.prepare()
    inp = input_ids
    try:
      time = 0.0
      start_index = load_checkpoint()
      for i in range(start_index + 1, len(input_ids)):
        chunk = input_ids[i]           # shape: [4, 1024, 2560]
        start = perf_counter()
        out = server.infer(chunk)
        time = perf_counter() - start
        print(f"Time for chunk {i}: {time:.2f} seconds")
        append_output(out.detach())
        save_checkpoint(i)
    except OOMException:
      time = float("inf")
      print(f"OOM for {method}, {n_gpus} GPUs and shape {inp.shape}")
    except Exception as e:
      print(f"Exception {e} for {method} with {n_gpus} GPUs and shape inp.shape")
      time = -1

if __name__ == "__main__":
  main()
