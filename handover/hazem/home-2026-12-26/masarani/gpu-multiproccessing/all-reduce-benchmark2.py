import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# List of dtypes to test
DTYPES = [
    torch.float64,
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float8_e5m2,
    torch.float8_e4m3fn
]

# Optional float8 dtypes (only supported on some GPUs)
if hasattr(torch, "float8_e5m2"):
    DTYPES.append(torch.float8_e5m2)
if hasattr(torch, "float8_e4m3fn"):
    DTYPES.append(torch.float8_e4m3fn)

def run_allreduce(rank, world_size, matrix_size, dtype):
    dist.init_process_group(
        backend="nccl", init_method="tcp://127.0.0.1:12355",
        rank=rank, world_size=world_size
    )
    torch.cuda.set_device(rank)

    # Create matrix
    A = torch.ones((matrix_size, matrix_size), dtype=dtype, device=f"cuda:{rank}")

    # Handle float8 workaround
    compute_tensor = A
    # if dtype in [torch.float8_e5m2, torch.float8_e4m3fn]:
    #     compute_tensor = A.to(torch.float16)  # convert to supported dtype

    # Warmup
    for _ in range(3):
        dist.all_reduce(compute_tensor)

    # Measure time
    torch.cuda.synchronize()
    start = time.time()
    dist.all_reduce(compute_tensor)
    torch.cuda.synchronize()
    end = time.time()

    size_bytes = A.numel() * A.element_size()
    size_gb = size_bytes / (1024 ** 3)

    if rank == 0:
        print(
            f"Rank {rank} | dtype={dtype} | stored={A.dtype} "
            f"| reduced={compute_tensor.dtype} "
            f"| size={size_gb:.4f} GB | time={end-start:.6f} sec"
        )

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
