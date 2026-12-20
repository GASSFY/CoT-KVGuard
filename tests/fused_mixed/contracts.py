"""Frozen integer-code contract for the original CoT-KVGuard fake-quantizers.

The production quantizers return dequantized BF16 only. This module extracts the
integer codes, FP32 scale, and FP32 affine minimum (the zero-point) using the
same rounding as the PyTorch path of ``fake_quant_last_dim``:

    qmax  = 2**n_bits - 1
    mn    = amin(group)
    scale = clamp((amax(group) - mn) / qmax, min=1e-6)
    code  = round((x - mn) / scale).clamp(0, qmax)
    x_hat = code * scale + mn

``group_size`` is read from the caller; it is not assumed to be 32. Codes are
produced from the original tensor, never by re-quantizing a fake-quant BF16
result. Triton fused-quant kernels are not used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


LEVEL_TO_BITS = {0: 2, 1: 4, 2: 8, 3: 16}


def affine_group_codes(
    x: torch.Tensor,
    n_bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize along the last dimension. Returns codes, minimum, scale, dequant."""
    if n_bits not in (2, 4, 8):
        raise ValueError(f"n_bits must be 2, 4 or 8, got {n_bits}")
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    d = orig_shape[-1]
    pad = 0 if d % group_size == 0 else group_size - (d % group_size)
    flat = x.float().reshape(-1, d)
    if pad:
        flat = F.pad(flat.unsqueeze(1), (0, pad), mode="replicate").squeeze(1)
    grouped = flat.reshape(-1, group_size)
    qmax = float((1 << n_bits) - 1)
    mn = grouped.amin(dim=1, keepdim=True)
    mx = grouped.amax(dim=1, keepdim=True)
    scale = torch.clamp((mx - mn) / qmax, min=1e-6)
    code = torch.round((grouped - mn) / scale).clamp(0.0, qmax)
    deq = code * scale + mn
    n_rows = flat.shape[0]
    n_groups = (d + pad) // group_size
    codes = code.reshape(n_rows, n_groups, group_size).to(torch.uint8)
    minimum = mn.reshape(n_rows, n_groups)
    scale_out = scale.reshape(n_rows, n_groups)
    if pad:
        deq = deq.reshape(n_rows, d + pad)[:, :d]
    deq = deq.reshape(orig_shape).to(orig_dtype)
    return codes, minimum, scale_out, deq


def quantize_k_time_grouped_codes(
    k_slice: torch.Tensor,
    n_bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K is grouped along the token axis. ``k_slice`` is ``[B, H, T, D]``."""
    if n_bits >= 16:
        raise ValueError("BF16 channels have no integer codes")
    y = k_slice.transpose(-1, -2).contiguous()
    codes, mn, scale, deq = affine_group_codes(y, n_bits, group_size)
    b, h, d, t_pad_groups = k_slice.shape[0], k_slice.shape[1], k_slice.shape[3], codes.shape[1]
    t = k_slice.shape[2]
    group_elems = t_pad_groups * group_size
    codes = codes.reshape(b, h, d, group_elems)[..., :t].transpose(-1, -2).contiguous()
    deq = deq.transpose(-1, -2).contiguous()
    mn = mn.reshape(b, h, d, t_pad_groups)
    scale = scale.reshape(b, h, d, t_pad_groups)
    return codes, mn, scale, deq


def quantize_k_by_level_map_codes(
    k_slice: torch.Tensor,
    lvl_hd: np.ndarray | torch.Tensor,
    group_size: int,
) -> dict[str, Any]:
    """Match ``quantize_k_by_level_map``: per-channel bitwidth, time-grouped affine."""
    if isinstance(lvl_hd, np.ndarray):
        levels = torch.from_numpy(lvl_hd.copy()).to(device=k_slice.device)
    else:
        levels = lvl_hd.to(device=k_slice.device)
    if levels.ndim != 2:
        raise ValueError("lvl_hd must be [H, D]")
    h_kv, d = levels.shape
    if k_slice.shape[1] != h_kv or k_slice.shape[-1] != d:
        raise ValueError(f"K {tuple(k_slice.shape)} does not match levels {(h_kv, d)}")
    bits = torch.zeros_like(levels, dtype=torch.int64)
    for lvl, n_bits in LEVEL_TO_BITS.items():
        bits = torch.where(levels == lvl, torch.tensor(n_bits, device=levels.device), bits)
    if bool((bits == 0).any()):
        raise ValueError("level map contains unknown codes")
    if bool((bits == 16).any()):
        raise ValueError("packed mixed-precision path requires INT2/INT4/INT8 only")

    b, _, t, _ = k_slice.shape
    n_groups = (t + group_size - 1) // group_size
    codes = torch.zeros((b, h_kv, t, d), dtype=torch.uint8, device=k_slice.device)
    minimum = torch.zeros((b, h_kv, d, n_groups), dtype=torch.float32, device=k_slice.device)
    scale = torch.zeros_like(minimum)
    deq = torch.empty_like(k_slice)
    for n_bits in (2, 4, 8):
        ch_mask = bits == n_bits
        if not bool(ch_mask.any()):
            continue
        c, mn, sc, hat = quantize_k_time_grouped_codes(k_slice, n_bits, group_size)
        codes = torch.where(ch_mask.view(1, h_kv, 1, d), c, codes)
        mexp = ch_mask.view(1, h_kv, d, 1)
        minimum = torch.where(mexp, mn, minimum)
        scale = torch.where(mexp, sc, scale)
        deq = torch.where(ch_mask.view(1, h_kv, 1, d), hat, deq)
    return {
        "codes": codes,
        "minimum": minimum,
        "scale": scale,
        "dequant": deq,
        "bits": bits.to(torch.uint8),
        "group_size": group_size,
        "levels": levels.detach().cpu().numpy() if levels.device.type != "cpu" else levels.cpu().numpy(),
    }


def write_payload_tile_mask(
    v_slice: torch.Tensor,
    wo_norms_l: torch.Tensor,
    wo_perm_l: torch.Tensor,
    wo_block_w_l: torch.Tensor,
    n_int4_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the original write_payload 16-tile selection. No formula changes."""
    bsz, h_kv, t_p, d = v_slice.shape
    if bsz != 1 or t_p != 128 or d != 128:
        raise ValueError(f"Expected [1, H, 128, 128], got {tuple(v_slice.shape)}")
    device = v_slice.device
    idx_exp = wo_perm_l.to(device).view(1, h_kv, 1, d).expand(1, h_kv, t_p, d)
    v_sorted = torch.gather(v_slice, -1, idx_exp)
    tiles = v_sorted.view(h_kv, 4, 32, 4, 32)
    t_float = tiles.float()
    tile_range = t_float.amax(dim=(2, 4)) - t_float.amin(dim=(2, 4))
    wo_vec = wo_norms_l.to(device)
    tok_payload = (v_slice[0].float() * wo_vec.unsqueeze(1)).norm(dim=-1)
    grp_payload = tok_payload.view(h_kv, 4, 32).square().mean(dim=-1).sqrt()
    grp_payload = grp_payload / (grp_payload.mean(dim=-1, keepdim=True) + 1e-8)
    wb = wo_block_w_l.to(device)
    if wb.ndim == 2:
        wb = wb.unsqueeze(1)
    tile_score = grp_payload.unsqueeze(-1) * wb * (
        0.25 + 0.75 * tile_range / (tile_range.mean(dim=(1, 2), keepdim=True) + 1e-8)
    )
    flat_score = tile_score.view(h_kv, 16)
    _, top_idx = torch.topk(flat_score, k=n_int4_tiles, dim=-1)
    flat_mask = torch.zeros((h_kv, 16), dtype=torch.bool, device=device).scatter_(-1, top_idx, True)
    return v_sorted, flat_mask


def quantize_v_tile32_codes(
    v_slice: torch.Tensor,
    wo_norms_l: torch.Tensor,
    wo_perm_l: torch.Tensor,
    wo_invperm_l: torch.Tensor,
    wo_block_w_l: torch.Tensor,
    *,
    n_int4_tiles: int = 4,
    group_size: int = 32,
) -> dict[str, Any]:
    """Integer-code form of write_payload V. Dequant matches ``quantize_v_tile32``."""
    if group_size != 32:
        raise ValueError("write_payload tiles are defined as 32x32; group_size must be 32")
    v_sorted, flat_mask = write_payload_tile_mask(
        v_slice, wo_norms_l, wo_perm_l, wo_block_w_l, n_int4_tiles
    )
    h_kv = v_slice.shape[1]
    tiles = v_sorted.view(h_kv, 4, 32, 4, 32)
    c2, mn2, sc2, q2 = affine_group_codes(tiles, 2, 32)
    c4, mn4, sc4, q4 = affine_group_codes(tiles, 4, 32)
    tile_mask = flat_mask.view(h_kv, 4, 1, 4, 1)
    out_sorted = torch.where(tile_mask, q4, q2).view(1, h_kv, 128, 128)
    inv_exp = wo_invperm_l.to(v_slice.device).view(1, h_kv, 1, 128).expand_as(out_sorted)
    deq = torch.gather(out_sorted, -1, inv_exp)
    codes = torch.where(tile_mask, c4.view(h_kv, 4, 32, 4, 32), c2.view(h_kv, 4, 32, 4, 32))
    minimum = torch.where(
        flat_mask.view(h_kv, 4, 1, 4, 1),
        mn4.view(h_kv, 4, 32, 4, 1),
        mn2.view(h_kv, 4, 32, 4, 1),
    )
    scale = torch.where(
        flat_mask.view(h_kv, 4, 1, 4, 1),
        sc4.view(h_kv, 4, 32, 4, 1),
        sc2.view(h_kv, 4, 32, 4, 1),
    )
    mask_u16 = tile_mask_to_uint16(flat_mask)
    return {
        "codes_sorted": codes.to(torch.uint8),
        "minimum_sorted": minimum.squeeze(-1).contiguous(),
        "scale_sorted": scale.squeeze(-1).contiguous(),
        "tile_mask": flat_mask,
        "mask_u16": mask_u16,
        "dequant": deq,
        "v_sorted": v_sorted,
        "wo_perm": wo_perm_l,
        "wo_invperm": wo_invperm_l,
        "n_int4_tiles": n_int4_tiles,
        "group_size": group_size,
    }


def tile_mask_to_uint16(flat_mask: torch.Tensor) -> torch.Tensor:
    """``[H, 16]`` bool -> uint16, bit ``tile_id`` set iff INT4."""
    bits = torch.arange(16, device=flat_mask.device, dtype=torch.int64)
    packed = (flat_mask.to(torch.int64) << bits).sum(dim=-1)
    return packed.to(torch.int64)


def uint16_to_tile_mask(mask_u16: torch.Tensor) -> torch.Tensor:
    bits = torch.arange(16, device=mask_u16.device, dtype=torch.int64)
    return ((mask_u16.to(torch.int64).unsqueeze(-1) >> bits) & 1).bool()


def discover_quantizer_contract() -> dict[str, Any]:
    """Static description of the frozen production contract."""
    from cot_kvguard.presets import sweet_271
    from cot_kvguard.quant_ops import fake_quant_last_dim, quantize_k_time_grouped

    cfg = sweet_271()
    return {
        "k_function": "quantize_k_by_level_map -> quantize_k_time_grouped -> fake_quant_last_dim",
        "v_function": "quantize_v_tile32 / write_payload",
        "k_group_axis": "time",
        "v_group_axis": "channel (after wo_perm, 32x32 tiles)",
        "affine": "asymmetric min-max, zero-point = FP32 group minimum",
        "rounding": "torch.round (ties-to-even) on the PyTorch path",
        "scale": "clamp((amax-amin)/qmax, min=1e-6)",
        "k_levels": {0: "INT2", 1: "INT4", 2: "INT8", 3: "BF16 (not packed)"},
        "v_tiles": "16 tiles of 32x32; 4 INT4 + 12 INT2",
        "group_size_preset": cfg.group_size,
        "k_target_bits": cfg.k_target_bits,
        "k_int8_frac": cfg.k_int8_frac,
        "vp_mode": cfg.vp_mode,
        "kc_mode": cfg.kc_mode,
        "returns_integer_codes_natively": False,
        "fake_quant_symbol": fake_quant_last_dim.__name__,
        "k_time_grouped_symbol": quantize_k_time_grouped.__name__,
        "note": "Codes are extracted here; production still returns fake-quant BF16.",
    }


@dataclass
class QuantizerContract:
    group_size: int
    affine: str = "x_hat = code * scale + minimum"
    k_group_axis: str = "time"
    v_group_axis: str = "channel_after_wo_perm"
    extra: dict[str, Any] = field(default_factory=dict)
