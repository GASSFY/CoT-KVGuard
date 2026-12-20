"""S1 / R2: packed planes -> unpacked fake-quant BF16 -> SDPA.

S1 timings must include this unpack. S2a/S2b must not call it.
"""
from __future__ import annotations

import torch

from ..layout.k_segment_pack import PackedKPage, unpack_k_segments
from ..layout.v_plane_pack import PackedVPage, unpack_v_planes
from .sdpa_fake_quant import sdpa_fake_quant


def unpack_pages(
    k_pages: list[PackedKPage],
    v_pages: list[PackedVPage],
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = [unpack_k_segments(p) for p in k_pages]
    vals = [unpack_v_planes(p, dtype=keys[0].dtype) for p in v_pages]
    key = torch.cat(keys, dim=-2)
    val = torch.cat(vals, dim=-2)
    return key, val


def unpack_to_sdpa(
    query: torch.Tensor,
    k_pages: list[PackedKPage],
    v_pages: list[PackedVPage],
    *,
    valid_tokens: int | None = None,
    fp32_reference: bool = False,
) -> torch.Tensor:
    key, val = unpack_pages(k_pages, v_pages)
    return sdpa_fake_quant(
        query, key, val, valid_tokens=valid_tokens, fp32_reference=fp32_reference
    )
