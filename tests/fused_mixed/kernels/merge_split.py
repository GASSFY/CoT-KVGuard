"""Split-KV merge. Does not re-read K/V."""
from __future__ import annotations

import torch


def merge_split_partials(
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    partial_acc: torch.Tensor,
) -> torch.Tensor:
    """``partial_*`` has a split axis at dim=-2 for acc (``[B, H, S, D]``)
    and dim=-1 for m/l (``[B, H, S]``).
    """
    m = partial_m.amax(dim=-1)
    alpha = torch.exp(partial_m - m.unsqueeze(-1))
    l = (alpha * partial_l).sum(dim=-1)
    a = (alpha.unsqueeze(-1) * partial_acc).sum(dim=-2)
    return a / l.clamp_min(1e-30).unsqueeze(-1)
