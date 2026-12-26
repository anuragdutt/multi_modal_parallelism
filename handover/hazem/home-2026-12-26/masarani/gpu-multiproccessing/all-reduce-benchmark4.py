import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# FP8 types available in PyTorch 2.1+ (communication only)
FP8_DTYPES = ["float8_e5m2", "float8_e4m3fn"]

def run_allreduce(rank, world_size, matrix_size, fp8_dtype):
    dist.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:12355",
        rank=rank,
        world_size=world_size
    )
    torch.cuda.set_device(rank)

    # Create a tensor with FP8 dtype (communication only)
    if fp8_dtype == "float8_e5m2":
        dtype = torch.float8_e5m2
    elif fp8_dtype == "float8_e4m3fn":
        dtype = torch.float8_e4m3fn
    else:
        raise ValueError(f"Unsupported FP8 dtype {fp8_dtype}")

    # PyTorch allows FP8 tensors for communication, initialize as ones
    A = torch.ones((matrix_size, matrix_size), dtype=dtype, device=f"cuda:{rank}")

    # Warmup
    for _ in range(3):
        dist.all_reduce(A)

    # Measure all-reduce time
    torch.cuda.synchronize()
    start = time.time()
    dist.all_reduce(A)
    torch.cuda.synchronize()
    end = time.time()

    size_bytes = A.numel() * A.element_size()
    size_gb = size_bytes / (1024 ** 3)

    if rank == 0:
        print(
            f"FP8 dtype={fp8_dtype} | size={size_gb:.4f} GB | all-reduce time={end-start:.6f} sec"
        )

    dist.destroy_process_group()


def main():
    world_size = torch.cuda.device_count()
    if world_size < 2:
        print("Need at least 2 GPUs for this test.")
        return

    matrix_size = 25000  # adjust for your GPU memory
    for fp8_dtype in FP8_DTYPES:
        print(f"\n=== Testing FP8 dtype {fp8_dtype} ===")
        mp.spawn(
            run_allreduce,
            args=(world_size, matrix_size, fp8_dtype),
            nprocs=world_size,
            join=True
        )

if __name__ == "__main__":
    main()
