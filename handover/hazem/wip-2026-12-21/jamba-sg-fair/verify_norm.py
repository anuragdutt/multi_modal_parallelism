"""Check the real mixer normalization dispatch with CPU projection stand-ins."""

from types import SimpleNamespace

import torch

from vllm.model_executor.layers.mamba.mamba_mixer import MambaMixer

torch.manual_seed(701)
widths = (256, 16, 16)
inputs = torch.randn(4, sum(widths))
names = ("dt", "B", "C")
for split in (False, True):
    calls = []
    modules = []
    for name, width in zip(names, widths, strict=True):
        mod = torch.nn.RMSNorm(width, eps=1e-5)
        mod.weight.data.uniform_(0.25, 1.5)
        mod.register_forward_hook(
            lambda m, args, y, name=name, calls=calls: calls.append(
                (name, tuple(y.shape))
            )
        )
        modules.append(mod)
    mixer = SimpleNamespace(
        is_lora_enabled=False,
        sg_exchange=SimpleNamespace(reduce=lambda x: x) if split else None,
        x_proj=lambda x: (x, None),
        dt_proj=lambda x: (x, None),
        time_step_rank=widths[0],
        ssm_state_size=widths[1],
        use_rms_norm=True,
        dt_layernorm=modules[0],
        b_layernorm=modules[1],
        c_layernorm=modules[2],
    )
    dt, b, c = MambaMixer._ssm_transform(mixer, inputs)
    assert calls == list(zip(names, [(4, w) for w in widths], strict=True))
    for actual, x, layer in zip(
        (dt.T, b, c), inputs.split(widths, dim=-1), modules, strict=True
    ):
        ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        torch.testing.assert_close(actual, ref * layer.weight)
    print("SG" if split else "TP", calls)
