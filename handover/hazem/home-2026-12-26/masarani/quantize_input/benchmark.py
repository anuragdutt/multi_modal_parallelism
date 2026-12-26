import torch
import csv
import os
import pandas as pd
import pickle as pkl
from datetime import datetime
from pathlib import Path
from inference_server import InferenceServer, OOMException
from mamba_server import server_factory
from time import perf_counter
import traceback

# Parameters

def main():
  method = "TP"
  n_gpus = 4
  batch_size = 16
  seq_len = 256
  embedding_sz = 2560

  server = server_factory(method, n_gpus)
  server.prepare()
  inp = torch.randint(1, int(5e4), size=(batch_size, seq_len, embedding_sz), dtype=torch.float16, device='cpu') # type: ignore
  try:
    start = perf_counter()
    server.infer(inp)
    time = perf_counter() - start
  except OOMException:
    time = float("inf")
    print(f"OOM for {method}, {n_gpus} GPUs and shape {inp.shape}")
  except Exception as e:
    print(f"Exception for {method} with {n_gpus} GPUs and shape {inp.shape}")
    print(e, traceback.format_exc())
  
  print(f"Time for {method}, {n_gpus} GPUs and shape {inp.shape}: {time:.2f} seconds")

  server.destroy()

if __name__ == "__main__":
  main()
