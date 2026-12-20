"""Exact integer bit-packing. INT2 = 4 codes/byte, INT4 = 2, INT8 = 1.

Within a byte the lowest bits hold the first code, matching
``quant_ops.pack_affine_last_dim``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pack_codes(codes: torch.Tensor, n_bits: int) -> torch.Tensor:
    if n_bits not in (2, 4, 8):
        raise ValueError(f"n_bits must be 2, 4 or 8, got {n_bits}")
    if codes.dtype != torch.uint8:
        codes = codes.to(torch.uint8)
    if n_bits == 8:
        return codes.contiguous()
    per_byte = 8 // n_bits
    n = codes.shape[-1]
    pad = (per_byte - (n % per_byte)) % per_byte
    if pad:
        codes = F.pad(codes, (0, pad))
    packed = codes.reshape(*codes.shape[:-1], -1, per_byte)
    shifts = torch.arange(per_byte, device=codes.device, dtype=torch.uint8) * n_bits
    return (packed << shifts).sum(dim=-1).to(torch.uint8)


def unpack_codes(packed: torch.Tensor, n_bits: int, n_elems: int | None = None) -> torch.Tensor:
    if n_bits not in (2, 4, 8):
        raise ValueError(f"n_bits must be 2, 4 or 8, got {n_bits}")
    if n_bits == 8:
        codes = packed
    else:
        per_byte = 8 // n_bits
        shifts = torch.arange(per_byte, device=packed.device, dtype=torch.uint8) * n_bits
        mask = torch.tensor((1 << n_bits) - 1, device=packed.device, dtype=torch.uint8)
        codes = ((packed.unsqueeze(-1) >> shifts) & mask).reshape(*packed.shape[:-1], -1)
    if n_elems is not None:
        codes = codes[..., :n_elems]
    return codes.contiguous()
