import os 

import torch
import torch.multiprocessing as mp
import torch.distributed as dist

from model.configuration_mamba2 import Mamba2Config
from model.modeling_mamba2 import Mamba2ForCausalLM


def split_weights(state_dict: dict, world_size: int, rank: int, config: Mamba2Config) -> dict:
    split_dict = {}
    for key, tensor in state_dict.items():
        ssm_state_size = config.state_size
        n_groups = config.n_groups
        intermediate_size = config.intermediate_size
        num_heads = config.num_heads

        if "mixer.in_proj" in key:
            # tensor shape: [18560, 4096] 
            
            gate, hidden_states, B, C, dt = torch.split(
                state_dict[key],
                [intermediate_size, intermediate_size, n_groups * ssm_state_size, n_groups * ssm_state_size, num_heads],
                dim=0
            )
            
            gate_chunck = gate.chunk(world_size, dim=0)[rank]
            hidden_states_chunck = hidden_states.chunk(world_size, dim=0)[rank]
            B_chunck = B.chunk(world_size, dim=0)[rank]
            C_chunck = C.chunk(world_size, dim=0)[rank]
            dt_chunck = dt.chunk(world_size, dim=0)[rank]
            
            split_dict[key] = torch.cat([gate_chunck, hidden_states_chunck, B_chunck, C_chunck, dt_chunck], dim=0)
        
        elif "mixer.conv1d" in key:
            # torch.Size([10240, 1, 4])
            
            hidden_states, B, C = torch.split(
                state_dict[key],
                [intermediate_size, n_groups * ssm_state_size, n_groups * ssm_state_size],
                dim=0
            )

            hidden_states_chunck = hidden_states.chunk(world_size, dim=0)[rank]
            B_chunck = B.chunk(world_size, dim=0)[rank]
            C_chunck = C.chunk(world_size, dim=0)[rank]

            split_dict[key] = torch.cat([hidden_states_chunck, B_chunck, C_chunck], dim=0)
        
        elif "mixer.out_proj" in key:
            # torch.Size([4096, 8192])
            split_dict[key] = state_dict[key].chunk(world_size, dim=-1)[rank]

        elif ".mixer.dt_bias" in key or "mixer.A_log" in key or "mixer.D" in key or "mixer.norm" in key:

            split_dict[key] = state_dict[key].chunk(world_size, dim=0)[rank]

        else:

            split_dict[key] = state_dict[key]

    return split_dict


def worker(rank: int, world_size: int, device_map: dict[int, str], num_cycles: int):

    device = device_map[rank]
    config = Mamba2Config.from_pretrained("mistralai/Mamba-Codestral-7B-v0.1")
    config.world_size = world_size
    config.rank = rank

    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    state_dict = torch.load("model/state_dict.pt")
    split_state_dict = split_weights(state_dict, world_size, rank, config)

    model = Mamba2ForCausalLM(config).to(device)

    model.load_state_dict(split_state_dict, strict=False)

    inp = torch.load("input/input_ids.pt").to(device)

    batch_size, seq_len = inp.shape

    with torch.no_grad():
        for i in range(num_cycles):

            print(f"Running forward pass {i+1}/{num_cycles} with batch_size={batch_size}, seq_len={seq_len}, world_size={world_size}")
            # Forward pass
            out = model(inp)

            if rank == 0:
                torch.save(out.logits, f"results/dist_{batch_size}_{seq_len}_{i}_{world_size}.pt")
                print(f"results/dist_{batch_size}_{seq_len}_{i}_{world_size}.pt is saved successfully. With shape: {out.logits.shape}")


if __name__ == "__main__":

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    world_size = 2
    device_map = {0: "cuda:0", 1: "cuda:1"}

    num_cycles = 1

    processes = []
    for i in range(world_size):
        p = mp.Process(
            target=worker,
            args=(i, world_size, device_map, num_cycles)
        )
        p.start()
        processes.append(p)
    
    for p in processes:
        p.join()

