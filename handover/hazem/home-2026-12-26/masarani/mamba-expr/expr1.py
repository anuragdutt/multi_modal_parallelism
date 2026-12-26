import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel, MambaConfig

# Create config
config = MambaConfig(
    d_model=256,
    n_layer=4,
    vocab_size=5000
)

# Create model
model = MambaLMHeadModel(config)

print(model)
