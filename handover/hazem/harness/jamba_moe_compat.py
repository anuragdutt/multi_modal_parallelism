def register():
    import torch
    from vllm import _custom_ops as ops

    kernel = torch.ops._moe_C.topk_softmax.default
    if kernel._schema.arguments[-1].name != "is_padding":
        return

    def topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize=False,
        e_score_correction_bias=None,
    ):
        kernel(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            renormalize,
            e_score_correction_bias,
            None,
        )

    ops.topk_softmax = topk_softmax
