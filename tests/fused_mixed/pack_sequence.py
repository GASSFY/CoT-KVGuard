"""Helpers to pack a tensor sequence into mixed-precision pages."""
from __future__ import annotations

import numpy as np
import torch

from .contracts import quantize_k_by_level_map_codes, quantize_v_tile32_codes
from .layout.k_permutation import KPermutation, build_k_permutation
from .layout.k_segment_pack import PackedKPage, pack_k_segments
from .layout.v_plane_pack import PackedVPage, pack_v_planes


def pad_to_page(x: torch.Tensor, page_size: int = 128) -> tuple[torch.Tensor, int]:
    t = x.shape[-2]
    pad = (page_size - (t % page_size)) % page_size
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
    return x, t


def pack_kv_pages(
    key: torch.Tensor,
    value: torch.Tensor,
    levels_hd: np.ndarray,
    wo_norms: torch.Tensor,
    wo_perm: torch.Tensor,
    wo_invperm: torch.Tensor,
    wo_block_w: torch.Tensor,
    *,
    group_size: int = 32,
    page_size: int = 128,
    n_int4_tiles: int = 4,
    permutation: KPermutation | None = None,
) -> tuple[list[PackedKPage], list[PackedVPage], KPermutation, torch.Tensor, torch.Tensor]:
    """Quantize + pack. Returns pages, permutation, and fake-quant K/V references."""
    if key.shape != value.shape:
        raise ValueError("K and V must share shape")
    if key.shape[0] != 1:
        raise ValueError("packer currently requires B=1")
    k_pad, valid_t = pad_to_page(key, page_size)
    v_pad, _ = pad_to_page(value, page_size)
    perm = permutation or build_k_permutation(levels_hd)
    k_pages: list[PackedKPage] = []
    v_pages: list[PackedVPage] = []
    k_hats = []
    v_hats = []
    n_pages = k_pad.shape[-2] // page_size
    remaining = valid_t
    for pi in range(n_pages):
        sl = slice(pi * page_size, (pi + 1) * page_size)
        k_page = k_pad[:, :, sl, :]
        v_page = v_pad[:, :, sl, :]
        kq = quantize_k_by_level_map_codes(k_page, levels_hd, group_size)
        vq = quantize_v_tile32_codes(
            v_page, wo_norms, wo_perm, wo_invperm, wo_block_w, n_int4_tiles=n_int4_tiles, group_size=32
        )
        valid = min(page_size, remaining)
        k_pages.append(
            pack_k_segments(
                kq["codes"], kq["minimum"], kq["scale"], perm,
                valid_tokens=valid, group_size=group_size,
            )
        )
        v_pages.append(
            pack_v_planes(
                vq["codes_sorted"], vq["minimum_sorted"], vq["scale_sorted"],
                vq["mask_u16"], wo_perm, wo_invperm, n_int4_tiles=n_int4_tiles,
            )
        )
        k_hats.append(kq["dequant"])
        v_hats.append(vq["dequant"])
        remaining = max(0, remaining - page_size)
    k_hat = torch.cat(k_hats, dim=-2)[:, :, :valid_t, :]
    v_hat = torch.cat(v_hats, dim=-2)[:, :, :valid_t, :]
    return k_pages, v_pages, perm, k_hat, v_hat
