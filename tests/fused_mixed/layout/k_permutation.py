"""Stable per-(layer, kv_head) channel permutation: INT2 -> INT4 -> INT8.

Within a precision, channels stay in original index order. One permutation is
shared by every GQA query head that maps to the KV head. Apply to RoPE-Q and
RoPE-K together so Q'K'^T = QK^T.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class KPermutation:
    perm: torch.Tensor
    invperm: torch.Tensor
    n_int2: torch.Tensor
    n_int4: torch.Tensor
    n_int8: torch.Tensor

    def for_head(self, head: int) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
        return (
            self.perm[head],
            self.invperm[head],
            int(self.n_int2[head]),
            int(self.n_int4[head]),
            int(self.n_int8[head]),
        )


def build_k_permutation(levels: np.ndarray | torch.Tensor) -> KPermutation:
    """``levels`` is ``[H, D]`` with 0=INT2, 1=INT4, 2=INT8."""
    if isinstance(levels, np.ndarray):
        lvl = torch.from_numpy(np.asarray(levels).copy())
    else:
        lvl = levels.detach().cpu()
    if lvl.ndim != 2:
        raise ValueError("levels must be [H, D]")
    if bool(((lvl < 0) | (lvl > 2)).any()):
        raise ValueError("packed K permutation requires levels in {0,1,2}")
    h, d = lvl.shape
    perm = torch.empty((h, d), dtype=torch.int64)
    n2 = torch.empty(h, dtype=torch.int64)
    n4 = torch.empty(h, dtype=torch.int64)
    n8 = torch.empty(h, dtype=torch.int64)
    arange = torch.arange(d)
    for hi in range(h):
        row = lvl[hi]
        i2 = arange[row == 0]
        i4 = arange[row == 1]
        i8 = arange[row == 2]
        perm[hi] = torch.cat([i2, i4, i8], dim=0)
        n2[hi], n4[hi], n8[hi] = i2.numel(), i4.numel(), i8.numel()
        if int(n2[hi] + n4[hi] + n8[hi]) != d:
            raise ValueError("permutation does not cover all channels")
    inv = torch.empty_like(perm)
    inv.scatter_(1, perm, torch.arange(d).expand(h, d))
    return KPermutation(perm=perm, invperm=inv, n_int2=n2, n_int4=n4, n_int8=n8)


def apply_channel_perm(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """``x`` is ``[..., D]``, ``perm`` is ``[..., D]`` or ``[D]`` broadcastable."""
    return x.gather(-1, perm.expand_as(x))
