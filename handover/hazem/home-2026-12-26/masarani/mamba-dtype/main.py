import os
import torch
import torch.nn as nn
import numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp
from mixer import *
import pickle as pkl
from time import time

def setup_environment(world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(23456)
    os.environ['WORLD_SIZE'] = str(world_size)
    # dist.init_process_group(backend='nccl', rank=0, world_size=2)

def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()

def make_config(config: MambaConfig, world: int):
    return MambaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size // world,
        state_size=config.state_size,
        num_hidden_layers=config.num_hidden_layers,
        layer_norm_epsilon=config.layer_norm_epsilon,
        pad_token_id=config.pad_token_id,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        expand=config.expand,
        conv_kernel=config.conv_kernel,
        use_bias=config.use_bias,
        use_conv_bias=config.use_conv_bias,
        hidden_act=config.hidden_act,
        initializer_range=config.initializer_range,
        residual_in_fp32=config.residual_in_fp32,
        time_step_rank=config.time_step_rank,
        time_step_scale=config.time_step_scale,
        time_step_min=config.time_step_min,
        time_step_max=config.time_step_max,
        time_step_init_scheme=config.time_step_init_scheme,
        time_step_floor=config.time_step_floor,
        rescale_prenorm_residual=config.rescale_prenorm_residual,
        use_cache=config.use_cache,
        use_mambapy=config.use_mambapy,
    )

def synchronize_weights(mixer1: MambaMixer, mixer2: MambaMixer):
    if mixer2.hidden_size > mixer1.hidden_size:
        return synchronize_weights(mixer2, mixer1)
    # From this point, it is fixed that mixer1 is the larger Mixer layer and we are splitting that layer here
    splits = mixer1.hidden_size // mixer2.hidden_size
    index = mixer2.config.rank

    assert mixer1.conv1d.groups % splits == 0

    in_proj_wt_splits = mixer1.in_proj.weight.tensor_split(splits * 2, dim=0)
    in_proj_bias_splits = mixer1.in_proj.bias.tensor_split(splits * 2, dim=0) if mixer1.in_proj.bias is not None else None
    mixer2.in_proj.weight = nn.Parameter(torch.cat((in_proj_wt_splits[index], in_proj_wt_splits[splits+index])))
    mixer2.in_proj.bias = nn.Parameter(torch.cat((in_proj_bias_splits[index], in_proj_bias_splits[splits+index]))) if in_proj_bias_splits else None

    mixer2.conv1d.weight = nn.Parameter(mixer1.conv1d.weight.tensor_split(splits, dim=0)[index].clone())
    mixer2.conv1d.bias = nn.Parameter(mixer1.conv1d.bias.tensor_split(splits, dim=0)[index].clone())
    mixer2.conv1d.groups = mixer1.conv1d.groups // splits

    mixer2.x_proj.weight = nn.Parameter(mixer1.x_proj.weight.tensor_split(splits, dim=-1)[index].clone())

    mixer2.dt_proj.weight = nn.Parameter(mixer1.dt_proj.weight.tensor_split(splits, dim=0)[index].clone())
    mixer2.dt_proj.bias = nn.Parameter(mixer1.dt_proj.bias.tensor_split(splits, dim=0)[index].clone())

    mixer2.out_proj.weight = nn.Parameter(mixer1.out_proj.weight.tensor_split(splits, dim=-1)[index].clone())
    if index == 0 and mixer1.out_proj.bias is not None:
        mixer2.out_proj.bias = nn.Parameter(mixer1.out_proj.bias.clone())
    else:
        mixer2.out_proj.bias = None

    mixer2.A_log = nn.Parameter(mixer1.A_log.tensor_split(splits, dim=0)[index].clone())
    mixer2.D = nn.Parameter(mixer1.D.tensor_split(splits, dim=0)[index].clone())

def split_model(full_model: MambaModel):
    world = int(os.environ['WORLD_SIZE'])
    full_config = full_model.config
    
    assert full_config.hidden_size % world == 0

    models = []
    for i in range(world):
        # config = MambaConfig(hidden_size=full_config.hidden_size // world, use_bias=full_config.use_bias, use_conv_bias=full_config.use_conv_bias, use_cache=False, use_mambapy=False)
        config = make_config(full_config, world)
        config.rank = i
        config.world_size = world
        model = MambaModel(config)
        for block, full_block in zip(model.layers, full_model.layers):
            block.norm.weight = nn.Parameter(full_block.norm.weight.clone())
            block.norm.variance_epsilon = full_block.norm.variance_epsilon
            synchronize_weights(full_block.mixer, block.mixer)
        model.norm_f.weight = nn.Parameter(full_model.norm_f.weight.clone())
        model.norm_f.variance_epsilon = full_model.norm_f.variance_epsilon
        models.append(model)

    print(f'Split models successfully. Will return {len(models)} models')
    return models

def run(rank: int, input: torch.Tensor, models: list[MambaModel]):
    device = torch.device(f'cuda:{rank}')
    # dist.init_process_group(backend='nccl', rank=rank, world_size=len(models), device_id=device)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl",
                                init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                                 rank=0, 
                                 world_size=len(models), 
                                 device_id=device)

    
    try:
        print(f'[Rank {rank}] | Started run')
        
        # 1️⃣ Move model to GPU
        t0 = time()
        model = models[rank].eval().to(device)
        t1 = time()
        print(f'[Rank {rank}] | Model to GPU: {t1 - t0:.4f}s')
        
        # 2️⃣ Move input to GPU
        t2 = time()
        input_device = input.to(device)
        t3 = time()
        print(f'[Rank {rank}] | Input to GPU ({input_device.shape}): {t3 - t2:.4f}s')
        
        # 3️⃣ Forward pass
        t4 = time()
        output = model(inputs_embeds=input_device, output_hidden_states=True)
        t5 = time()
        print(f'[Rank {rank}] | Forward pass: {t5 - t4:.4f}s')
        
        out = output.last_hidden_state
        
        # 4️⃣ Optional: distributed reduce (uncomment if used)
        # t6 = time()
        # dist.all_reduce(out)
        # t7 = time()
        # print(f'[Rank {rank}] | All-reduce: {t7 - t6:.4f}s')
        
        print(f'[Rank {rank}] | Finished distributed run')
        
        if rank == 0:
            print(f'TP Mixer took {t5 - t2:.4f}s (from input move to forward pass)', out.shape)
            with open('output.pkl', 'wb') as fp:
                pkl.dump(output, fp)

    except Exception as err:
        cleanup()
        raise err
    cleanup()

def main(dtype=torch.float32):
    world_size = 2
    
    t0 = time()
    setup_environment(world_size)
    print(f"Environment setup took {time() - t0:.4f}s")

    # Input: integer token IDs
    t0 = time()
    input_ids = torch.randint(1, int(5e4), size=(2, 16, 2560), dtype=torch.long, device='cpu')
    print(f"Input tokens shape: {input_ids.shape}")
    print(f"Input tensor creation took {time() - t0:.4f}s")

    # Load full model
    t0 = time()
    full_model = MambaModel.from_pretrained(
        "state-spaces/mamba-2.8b-hf",
        dtype=dtype,
        # device_map="cuda:0"
    )
    full_model.config.dtype = dtype
    print(f"Full model load took {time() - t0:.4f}s")

    # Inspect first layer (optional)
    t0 = time()
    layer = full_model.layers[0]
    print("Layer 0:", layer)
    for j, param in enumerate(layer.parameters()):
        print(f'Layer 0 parameter {j}', param.dtype)
    print(f"Layer inspection took {time() - t0:.4f}s")

    # Split model across processes
    t0 = time()
    models = split_model(full_model)
    print(f"Model split took {time() - t0:.4f}s")

    # Spawn workers to run the split model
    t0 = time()
    mp.start_processes(run, args=(input_ids, models), nprocs=world_size, join=True, start_method="spawn")
    print(f"Multiprocessing inference took {time() - t0:.4f}s")

    # Load split-model output
    t0 = time()
    with open('output.pkl', 'rb') as fp:
        split_model_output: MambaOutput = pkl.load(fp)
        split_model_out = split_model_output.last_hidden_state.cpu()
    print(f"Loading split-model output took {time() - t0:.4f}s")

    # Measure split-model inference time
    t0 = time()
    split_model_only = models[0].eval().cuda().to(dtype)
    with torch.no_grad():
        output = split_model_only(inputs_embeds=input_ids.cuda(), output_hidden_states=True)
        split_out = output.last_hidden_state.cpu()
    print(f"Split Mixer ({dtype}) inference took {time() - t0:.4f}s")

    return split_out

if __name__ == '__main__':
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # out16 = main(torch.float16)
    out32 = main(torch.float32)

    # ✅ Compare float16 vs float32 outputs
    # print("Outputs close:", torch.allclose(out16, out32, rtol=1e-3, atol=1e-4))
