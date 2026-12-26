import os
import time
import torch
import torch.multiprocessing as mp

# List of dtypes to test
DTYPES = [
    torch.float64,
    torch.float32,
    torch.float16
]

# Optional float8 dtypes (only supported on some GPUs)
if hasattr(torch, "float8_e5m2"):
    DTYPES.append(torch.float8_e5m2)
if hasattr(torch, "float8_e4m3fn"):
    DTYPES.append(torch.float8_e4m3fn)


def run_matmul(rank, world_size, matrix_size, dtype):
    torch.cuda.set_device(rank)

    # Create matrices
    A = torch.ones((matrix_size, matrix_size), dtype=dtype, device=f"cuda:{rank}")
    B = torch.ones((matrix_size, matrix_size), dtype=dtype, device=f"cuda:{rank}")

    # Handle float8 workaround if needed
    compute_A, compute_B = A, B
    # if dtype in [torch.float8_e5m2, torch.float8_e4m3fn]:
    #     compute_A = A.to(torch.float16)
    #     compute_B = B.to(torch.float16)

    # Warmup
    for _ in range(3):
        torch.matmul(compute_A, compute_B)

    # Measure time
    torch.cuda.synchronize()
    start = time.time()
    torch.matmul(compute_A, compute_B)
    torch.cuda.synchronize()
    end = time.time()

    size_bytes = A.numel() * A.element_size() * 2  # two matrices
    size_gb = size_bytes / (1024 ** 3)

    print(
        f"Rank {rank} | dtype={dtype} | stored={A.dtype} "
        f"| size={size_gb:.4f} GB | matmul_time={end-start:.6f} sec"
    )


def main():
    world_size = torch.cuda.device_count()
    if world_size < 1:
        print("Need at least 1 GPU for this test.")
        return

    matrix_size = 5000  # adjust for memory
    for dtype in DTYPES:
        print(f"\n=== Testing dtype {dtype} ===")
        mp.spawn(run_matmul,
                 args=(world_size, matrix_size, dtype),
                 nprocs=world_size,
                 join=True)


if __name__ == "__main__":
    main()
