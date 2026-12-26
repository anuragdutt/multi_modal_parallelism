import torch

from inference_server import OOMException
from mamba_server import server_factory
from time import perf_counter

# Parameters

# Will override below block of parameters
# BENCHMARK_INPUT_FILE = "mamba_results/max_batches_40G.csv"
BENCHMARK_INPUT_FILE = None

# TODO: Modify according to new benchmark inputs
# List of (method, n_gpus, batch_size, seq_len, embedding_size, dtype, comm_dtype) tuples
BENCHMARK_INPUTS = [("TP", 4, 1, 512, 2560, torch.float32, torch.float32)]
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


def main():
  
  

  for method, n_gpus, batch_size, seq_len, embedding_sz, dtype, comm_dtype in sorted(BENCHMARK_INPUTS):
    server = server_factory(method, n_gpus, quantize_dtype="float32")
    server.prepare()
    inp = torch.randint(1, int(5e4), size=(1, batch_size, seq_len, embedding_sz), dtype=torch.long, device='cpu')
    try:
      for i in range(len(inp)):
        chunk = inp[i]           # shape: [4, 1024, 2560]
        start = perf_counter()
        out = server.infer(chunk)
        time = perf_counter() - start
        print(f"Time for chunk {i}: {time:.2f} seconds")
    except OOMException:
      time = float("inf")
      print(f"OOM for {method}, {n_gpus} GPUs and shape {inp.shape}")
    except Exception as e:
      print(f"Exception {e} for {method} with {n_gpus} GPUs and shape inp.shape")
      time = -1

if __name__ == "__main__":
  main()
