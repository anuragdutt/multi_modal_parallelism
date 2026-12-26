import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Quantization configs
QUANT_MODES = {
    "fp32": None,            # baseline
    "int8": torch.qint8,
    "uint8": torch.quint8,
}

def quantize_tensor(t: torch.Tensor, qdtype):
    if qdtype is None:
        return t, t.dtype  # no quantization
    # Simple per-tensor affine quantization
    scale = t.abs().max() / 127
    zp = 0
    qt = torch.quantize_per_tensor(t.cpu(), scale, zp, qdtype)
    return qt, qt.dtype

def run_allreduce(rank, world_size, matrix_size, qdtype):
    dist.init_process_group(
        backend="nccl", init_method="tcp://127.0.0.1:12355",
        rank=rank, world_size=world_size
    )
    torch.cuda.set_device(rank)

    # Start with FP32 tensor
    A = torch.randn((matrix_size, matrix_size), dtype=torch.float32, device=f"cuda:{rank}")

    # Quantize (done on CPU, then move back to GPU)
    qt, stored_dtype = quantize_tensor(A, qdtype)

    if qdtype is None:
        compute_tensor = A
    else:
        # Cast quantized storage to float16 for reduction
        compute_tensor = qt.dequantize().to(torch.float16).cuda(rank)

    # Warmup
    for _ in range(3):
        dist.all_reduce(compute_tensor)

    # Timing
    torch.cuda.synchronize()
    start = time.time()
    dist.all_reduce(compute_tensor)
    torch.cuda.synchronize()
    end = time.time()

    # Report size (based on storage dtype)
    if qdtype is None:
        size_bytes = A.numel() * A.element_size()
    else:
        size_bytes = qt.numel() * qt.element_size()

    size_gb = size_bytes / (1024 ** 3)

    # Gather times
    elapsed = torch.tensor([end - start], device=f"cuda:{rank}")
    times = [torch.zeros(1, device=f"cuda:{rank}") for _ in range(world_size)]
    dist.all_gather(times, elapsed)

    if rank == 0:
        times = [t.item() for t in times]
        print(
            f"Quant={qdtype} | stored={stored_dtype} "
            f"| reduced={compute_tensor.dtype} "
            f"| size={size_gb:.4f} GB | "
            f"min={min(times):.6f}s | max={max(times):.6f}s | avg={sum(times)/len(times):.6f}s"
        )

    dist.destroy_process_group()

def main():
    world_size = torch.cuda.device_count()
    if world_size < 2:
        print("Need at least 2 GPUs")
        return

    matrix_size = 20000
    for name, qdtype in QUANT_MODES.items():
        print(f"\n=== Testing quantization: {name} ===")
        mp.spawn(run_allreduce,
                 args=(world_size, matrix_size, qdtype),
                 nprocs=world_size,
                 join=True)

if __name__ == "__main__":
    main()
