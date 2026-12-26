import torch.distributed as dist

import torch
import torch.nn as nn

def init():
    dist.init_process_group("nccl")
    rank = dist.get_rank()

    # Create tensor parallel groups
    tp_group0 = dist.new_group([0, 1])
    tp_group1 = dist.new_group([2, 3])

    return rank, tp_group0, tp_group1


class TPLinear(nn.Module):
    def __init__(self, in_dim, out_dim, tp_group):
        super().__init__()
        self.tp_group = tp_group
        self.world_size = dist.get_world_size(group=tp_group)

        self.local_out_dim = out_dim // self.world_size

        self.weight = nn.Parameter(
            torch.randn(in_dim, self.local_out_dim)
        )

    def forward(self, x):
        # local matmul
        local_out = x @ self.weight

        # gather outputs from all GPUs in group
        outputs = [torch.zeros_like(local_out) for _ in range(self.world_size)]
        dist.all_gather(outputs, local_out, group=self.tp_group)

        return torch.cat(outputs, dim=-1)
    
class Model0(nn.Module):
    def __init__(self, dim, tp_group):
        super().__init__()
        self.proj = TPLinear(dim, dim, tp_group)

    def forward(self, x):
        return self.proj(x)  # A
    
class Model1(nn.Module):
    def __init__(self, tp_group, lambda_val=0.5):
        super().__init__()
        self.tp_group = tp_group
        self.lambda_val = lambda_val

    def forward(self, x):
        B = torch.relu(self.lambda_val * x)

        # sync across TP group to keep tensors identical
        dist.all_reduce(B, group=self.tp_group)
        B /= dist.get_world_size(group=self.tp_group)

        return B
    
def exchange_AB(A, B, rank):
    # leaders:
    # rank 0 → Model0 leader
    # rank 2 → Model1 leader

    if rank == 0:
        dist.send(A, dst=2)
        dist.recv(B, src=2)

    elif rank == 2:
        dist.recv(A, src=0)
        dist.send(B, dst=0)

    return A, B

def run():
    rank, tp_group0, tp_group1 = init()

    dim = 16
    x = torch.randn(4, dim).cuda()

    if rank in [0, 1]:
        model = Model0(dim, tp_group0).cuda()
        is_model0 = True
    else:
        model = Model1(tp_group1).cuda()
        is_model0 = False

    for layer in range(4):

        if is_model0:
            A = model(x)
            B = torch.zeros_like(A)
        else:
            B = model(x)
            A = torch.zeros_like(B)

        # cross-group communication
        A, B = exchange_AB(A, B, rank)

        # broadcast inside each TP group
        if is_model0:
            dist.broadcast(B, src=0, group=tp_group0)
        else:
            dist.broadcast(A, src=2, group=tp_group1)

        # combine
        x = A * B

        print(f"Rank {rank} Layer {layer} mean {x.mean().item()}")