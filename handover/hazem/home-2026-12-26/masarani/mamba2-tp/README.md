# mamba2-tp

**Tensor Parallelism for Mamba2**

This project implements tensor-parallel (TP) inference for the [Mamba2](https://huggingface.co/docs/transformers/en/model_doc/mamba2) state-space model architecture, based on a modified version of the HuggingFace `transformers` `Mamba2ForCausalLM` implementation. It splits the mixer's projections and SSM parameters across multiple GPUs and validates that the distributed forward pass produces results consistent with the original single-GPU model.

The reference checkpoint used is [`mistralai/Mamba-Codestral-7B-v0.1`](https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1).

---

## Project Structure

```
.
├── input/
│   ├── gen_input.py          # Generates sample input_ids for benchmarking/validation
│   └── input_ids.pt          # Saved input tensor
├── model/
│   ├── configuration_mamba2.py   # Mamba2Config, extended with `world_size` / `rank`
│   ├── modeling_mamba2.py        # Mamba2 model modified to support tensor parallelism
│   └── state_dict.pt             # Cached full (non-sharded) model state dict
├── log/
│   ├── dist/                 # Intermediate tensors captured from the distributed (TP) run
│   ├── orig/                 # Intermediate tensors captured from the original (single-GPU) run
│   └── comp.ipynb            # Notebook comparing dist vs. orig intermediate tensors
├── results/                  # Final logits saved per (batch_size, seq_len, cycle, world_size)
├── run.py                    # Runs the original (non-parallel) Mamba2ForCausalLM
├── run_tp.py                 # Runs the tensor-parallel Mamba2 across multiple GPUs
├── load_state_dict.py        # Utility for loading/splitting state dicts
├── validate.py                # Validates TP outputs against the original outputs
└── LICENSE
```

## How It Works

`model/modeling_mamba2.py` is a fork of HuggingFace's `Mamba2Mixer`/`Mamba2Model` that adds distributed-parallel support via `torch.distributed`:

- **Sharded projections**: `in_proj`, `conv1d`, and `out_proj` are split across ranks along the head/channel dimension. Each rank only holds `num_heads / world_size` heads and `n_groups / world_size` groups.
- **Per-head SSM parameters**: `A_log`, `D`, `dt_bias`, and the gated RMSNorm are sharded per-rank alongside the heads they belong to.
- **Gated RMSNorm with distributed variance**: `MambaRMSNormGated` performs an `all_reduce` over the sum-of-squares across ranks so the normalization statistics match the non-parallel model exactly.
- **Residual handling**: only rank 0 adds the residual connection, and hidden states are `all_reduce`-summed after each block so every rank converges to the same activations.

`run_tp.py` loads the full state dict, shards it with `split_weights(...)` according to each rank, spawns one process per GPU with `torch.multiprocessing`, and runs the forward pass under `nccl` distributed backend. `run.py` runs the unmodified, non-parallel model as a baseline for comparison.

## Requirements

- Python 3.10+
- PyTorch (with CUDA + NCCL support)
- `transformers` (a version exposing `transformers.initialization`, `lazy_load_kernel`, and `modeling_layers.GradientCheckpointingLayer`)
- Multiple CUDA GPUs (for `run_tp.py`; `world_size = 2` by default)

Install dependencies, e.g.:

```bash
pip install torch transformers
```

## Usage

### 1. Generate input

```bash
python input/gen_input.py
```

### 2. Load Model

```bash
python load_state_dict.py
```

### 2. Run the original (non-parallel) model

```bash
python run.py
```

This loads `mistralai/Mamba-Codestral-7B-v0.1` on a single GPU and saves logits to `results/orig_{batch_size}_{seq_len}_{cycle}.pt`.

### 3. Run the tensor-parallel model

```bash
python run_tp.py
```

This shards the cached `model/state_dict.pt` across `world_size` GPUs (default: 2, on `cuda:0` / `cuda:1`) and saves logits to `results/dist_{batch_size}_{seq_len}_{cycle}_{world_size}.pt`.

### 4. Validate

```bash
python validate.py
```

Compares the distributed outputs in `results/dist_*.pt` against the baseline outputs in `results/orig_*.pt` to confirm numerical parity. Intermediate activations for deeper debugging are logged under `log/dist/` and `log/orig/`, and can be explored interactively in `log/comp.ipynb`.

## Results

The `results/` directory contains saved logits for different configurations, named as:

- `orig_{batch_size}_{seq_len}_{cycle}.pt` — baseline (single GPU)
- `dist_{batch_size}_{seq_len}_{cycle}_{world_size}.pt` — tensor-parallel run

These can be loaded with `torch.load(...)` and compared directly (e.g., via `torch.allclose`) to verify that tensor parallelism preserves model correctness.

## License

See [LICENSE](./LICENSE). The modified `modeling_mamba2.py` retains its original Apache 2.0 license header from the `state-spaces/mamba2` / HuggingFace `transformers` project.
