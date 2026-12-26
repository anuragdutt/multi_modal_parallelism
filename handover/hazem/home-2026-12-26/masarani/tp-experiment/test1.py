import torch
import torch.nn as nn
import torch.distributed as dist
import os

# -------------------------
# Setup distributed
# -------------------------
def setup():
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size

# -------------------------
# Model 0: Projection
# -------------------------
class Model0(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(x)  # A


# -------------------------
# Model 1: Activation path
# -------------------------
class Model1(nn.Module):
    def __init__(self, lambda_val=0.5):
        super().__init__()
        self.lambda_val = lambda_val

    def forward(self, x):
        return torch.relu(self.lambda_val * x)  # B


# -------------------------
# Sync function
# -------------------------
def sync_tensors(A, B, rank):
    """
    Exchange A and B between processes.
    """
    if rank == 0:
        # send A → rank 1
        dist.send(A, dst=1)
        # receive B from rank 1
        dist.recv(B, src=1)

    else:
        # receive A from rank 0
        dist.recv(A, src=0)
        # send B → rank 0
        dist.send(B, dst=0)

    return A, B


# -------------------------
# Main training loop
# -------------------------
def run():
    rank, _ = setup()

    dim = 8
    layers = 4  # start small (you can scale to 16)

    # Same input on both processes
    x = torch.randn(2, dim)

    model0 = Model0(dim)
    model1 = Model1()

    for layer in range(layers):

        if rank == 0:
            A = model0(x)
            B = torch.zeros_like(A)

        else:
            B = model1(x)
            A = torch.zeros_like(B)

        # 🔄 synchronize A and B
        A, B = sync_tensors(A, B, rank)

        # both compute next state
        x = A * B

        print(f"Rank {rank} | Layer {layer} | x mean: {x.mean().item()}")

    dist.destroy_process_group()


if __name__ == "__main__":
    run()