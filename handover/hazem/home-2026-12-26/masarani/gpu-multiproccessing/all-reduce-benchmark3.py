import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchao  # TorchAO for native FP8 support

# List of dtypes to test
DTYPES = [
    # torch.float64,
    # torch.float32,
    # torch.float16,
    torch.bfloat16,
]

# FP8 “mode” is handled via autocast, not as a dtype
FP8_DTYPES = ["fp8_e5m2", "fp8_e4m3fn"]


def run_allreduce(rank, world_size, matrix_size, dtype_or_fp8):
    dist.init_process_group(
        backend="nccl", init_method="tcp://127.0.0.1:12355",
        rank=rank, world_size=world_size
    )
    torch.cuda.set_device(rank)

    if dtype_or_fp8 in FP8_DTYPES:
        # FP8 handled via autocast
        with torchao.fp8_autocast(enabled=True):
            A = torch.ones((matrix_size, matrix_size), dtype=torch.float16, device=f"cuda:{rank}")
            for _ in range(3):  # warmup
                dist.all_reduce(A)
            torch.cuda.synchronize()
            start = time.time()
            dist.all_reduce(A)
            torch.cuda.synchronize()
            end = time.time()
    else:
        # normal dtypes
        A = torch.ones((matrix_size, matrix_size), dtype=dtype_or_fp8, device=f"cuda:{rank}")
        for _ in range(3):
            dist.all_reduce(A)
        torch.cuda.synchronize()
        start = time.time()
        dist.all_reduce(A)
        torch.cuda.synchronize()
        end = time.time()

    size_bytes = A.numel() * A.element_size()
    size_gb = size_bytes / (1024 ** 3)
    if rank == 0:
        print(f"Rank {rank} | dtype={dtype_or_fp8} | size={size_gb:.4f} GB | time={end-start:.6f} sec")

    dist.destroy_process_group()



def main():
    world_size = torch.cuda.device_count()
    if world_size < 2:
        print("Need at least 2 GPUs for this test.")
        return

    matrix_size = 25000  # adjust for memory
    for dtype in DTYPES:
        print(f"\n=== Testing dtype {dtype} ===")
        mp.spawn(run_allreduce,
                 args=(world_size, matrix_size, dtype),
                 nprocs=world_size,
                 join=True)

if __name__ == "__main__":
    main()
