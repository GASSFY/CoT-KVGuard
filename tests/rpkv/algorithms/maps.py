"""K level-map builders. A0/A1 keep sweet weights; A2/A3 use sqrt-only weights."""
from __future__ import annotations

import numpy as np
import torch


def head_weight_sweet(prior: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    hm = prior.float()
    hm_norm = hm / (hm.mean() + eps)
    return 0.30 + 0.70 * hm_norm.clamp(min=0.0).sqrt()


def head_weight_rpkv(prior: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    prior_norm = prior.float() / (prior.float().mean() + eps)
    return torch.sqrt(prior_norm.clamp_min(0.0))


def build_k_level_map_rpkv(
    q_abs: torch.Tensor,
    k_range: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    target_k_bits: float = 2.92,
    k_int8_frac: float = 0.02,
) -> np.ndarray:
    """Global INT8/INT4/INT2 allocation. Same quotas as ``build_k_level_map``."""
    n_l, n_h, d = q_abs.shape
    ch_sens = (q_abs.float() * k_range.float()).cpu()
    ch_norm = ch_sens / (ch_sens.mean(dim=-1, keepdim=True) + 1e-8)
    hw = head_weight.float().cpu().unsqueeze(-1)
    global_score = (hw * ch_norm).reshape(-1).numpy()
    total_c = n_l * n_h * d
    n_int8 = int(round(total_c * k_int8_frac))
    rem_extra = (target_k_bits - 2.0) * total_c - n_int8 * 6.0
    n_int4 = max(0, min(total_c - n_int8, int(round(rem_extra / 2.0))))
    order = np.argsort(-global_score)
    levels = np.zeros(total_c, dtype=np.int64)
    levels[order[:n_int8]] = 2
    levels[order[n_int8:n_int8 + n_int4]] = 1
    return levels.reshape(n_l, n_h, d)
