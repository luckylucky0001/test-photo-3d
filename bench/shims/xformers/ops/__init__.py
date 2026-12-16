"""xformers.ops.memory_efficient_attention -> torch scaled_dot_product_attention (any device)."""

import types

import torch.nn.functional as F


def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None, op=None):
    # xformers layout: (B, M, H, K); SDPA layout: (B, H, M, K)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=p, scale=scale)
    return out.transpose(1, 2)


class _Op:  # placeholders for xops.fmha.flash.FwOp / BwOp
    pass


fmha = types.SimpleNamespace(flash=types.SimpleNamespace(FwOp=_Op, BwOp=_Op))
