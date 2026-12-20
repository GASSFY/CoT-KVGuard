"""S0: original BF16 K/V + PyTorch SDPA."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sdpa_bf16(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    valid_tokens: int | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """``query`` is ``[B, Hq, Tq, D]``, ``key``/``value`` are ``[B, Hkv, Tk, D]``."""
    k = key
    v = value
    if valid_tokens is not None and valid_tokens < k.shape[-2]:
        k = k[..., :valid_tokens, :]
        v = v[..., :valid_tokens, :]
    return F.scaled_dot_product_attention(
        query.to(torch.bfloat16),
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        scale=scale,
        enable_gqa=(query.shape[1] != k.shape[1]),
    )
