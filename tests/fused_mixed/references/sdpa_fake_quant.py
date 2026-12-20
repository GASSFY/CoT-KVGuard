"""R1: fake-quant BF16 K/V + SDPA. This is the numerical target for S2a/S2b."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sdpa_fake_quant(
    query: torch.Tensor,
    key_hat: torch.Tensor,
    value_hat: torch.Tensor,
    *,
    valid_tokens: int | None = None,
    scale: float | None = None,
    fp32_reference: bool = False,
) -> torch.Tensor:
    k = key_hat
    v = value_hat
    if valid_tokens is not None and valid_tokens < k.shape[-2]:
        k = k[..., :valid_tokens, :]
        v = v[..., :valid_tokens, :]
    if fp32_reference:
        q = query.float()
        k = k.float()
        v = v.float()
        bq, hq, tq, d = q.shape
        hk = k.shape[1]
        if hq != hk:
            g = hq // hk
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
        att_scale = (d ** -0.5) if scale is None else scale
        logits = torch.matmul(q, k.transpose(-1, -2)) * att_scale
        weights = torch.softmax(logits, dim=-1)
        return torch.matmul(weights, v)
    return F.scaled_dot_product_attention(
        query.to(torch.bfloat16),
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        scale=scale,
        enable_gqa=(query.shape[1] != k.shape[1]),
    )
