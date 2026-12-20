"""Precision-grouped K packing: three contiguous code planes per page/head."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .bitpack import pack_codes, unpack_codes
from .k_permutation import KPermutation, apply_channel_perm


@dataclass
class PackedKPage:
    codes2: torch.Tensor
    codes4: torch.Tensor
    codes8: torch.Tensor
    min2: torch.Tensor
    min4: torch.Tensor
    min8: torch.Tensor
    scale2: torch.Tensor
    scale4: torch.Tensor
    scale8: torch.Tensor
    perm: torch.Tensor
    invperm: torch.Tensor
    n_int2: torch.Tensor
    n_int4: torch.Tensor
    n_int8: torch.Tensor
    valid_tokens: int
    group_size: int
    n_groups: int
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.bfloat16
    extra: dict = field(default_factory=dict)

    @property
    def payload_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.codes2, self.codes4, self.codes8,
            self.min2, self.min4, self.min8,
            self.scale2, self.scale4, self.scale8,
        )

    def to(self, device):
        tensors = {}
        for name, value in self.__dict__.items():
            tensors[name] = value.to(device) if torch.is_tensor(value) else value
        return PackedKPage(**tensors)


def _segment_channel_index(perm: torch.Tensor, offset: torch.Tensor, count: torch.Tensor, max_n: int) -> torch.Tensor:
    """``[H, max_n]`` original-channel indices, 0-padded past ``count``."""
    h, d = perm.shape
    ar = torch.arange(max_n, device=perm.device).view(1, max_n)
    pos = offset.view(h, 1) + ar
    safe = pos.clamp(0, d - 1)
    idx = perm.gather(1, safe)
    return torch.where(ar < count.view(h, 1), idx, torch.zeros_like(idx))


def _take_perm_channels(x: torch.Tensor, offset: torch.Tensor, count: torch.Tensor, max_n: int) -> torch.Tensor:
    """``x`` is ``[B, H, T, D]`` already permuted. Returns ``[B, H, T, max_n]``."""
    b, h, t, d = x.shape
    ar = torch.arange(max_n, device=x.device).view(1, 1, 1, max_n)
    pos = offset.view(1, h, 1, 1) + ar
    taken = x.gather(-1, pos.clamp(0, d - 1).expand(b, h, t, max_n))
    valid = ar < count.view(1, h, 1, 1)
    return torch.where(valid, taken, torch.zeros_like(taken))


def _take_meta(meta: torch.Tensor, channel_idx: torch.Tensor) -> torch.Tensor:
    """``meta`` is ``[B, H, D, G]``, ``channel_idx`` is ``[H, max_n]``."""
    b, h, _, g = meta.shape
    idx = channel_idx.view(1, h, -1, 1).expand(b, h, channel_idx.shape[1], g)
    return meta.gather(2, idx)


def pack_k_segments(
    codes: torch.Tensor,
    minimum: torch.Tensor,
    scale: torch.Tensor,
    permutation: KPermutation,
    *,
    valid_tokens: int | None = None,
    group_size: int = 32,
) -> PackedKPage:
    """Pack already-extracted codes. ``codes`` is ``[B, H, T, D]`` original order."""
    if codes.ndim != 4:
        raise ValueError("codes must be [B, H, T, D]")
    b, h, t, d = codes.shape
    device = codes.device
    perm = permutation.perm.to(device=device)
    n2 = permutation.n_int2.to(device=device)
    n4 = permutation.n_int4.to(device=device)
    n8 = permutation.n_int8.to(device=device)
    n2m, n4m, n8m = int(n2.max()), int(n4.max()), int(n8.max())
    off2 = torch.zeros(h, dtype=torch.int64, device=device)
    off4 = n2
    off8 = n2 + n4
    n_groups = (t + group_size - 1) // group_size
    t_pad = n_groups * group_size
    codes_pad = codes if t_pad == t else F.pad(codes, (0, 0, 0, t_pad - t))
    codes_perm = apply_channel_perm(codes_pad, perm.view(1, h, 1, d).expand_as(codes_pad))

    def plane(offset, count, max_n, n_bits):
        ch = _take_perm_channels(codes_perm, offset, count, max_n)
        grouped = ch.permute(0, 1, 3, 2).reshape(b, h, max_n, n_groups, group_size)
        ch_idx = _segment_channel_index(perm, offset, count, max_n)
        mn = _take_meta(minimum, ch_idx)
        sc = _take_meta(scale, ch_idx)
        return pack_codes(grouped, n_bits), mn.contiguous(), sc.contiguous()

    c2, min2, sc2 = plane(off2, n2, n2m, 2)
    c4, min4, sc4 = plane(off4, n4, n4m, 4)
    c8, min8, sc8 = plane(off8, n8, n8m, 8)
    return PackedKPage(
        codes2=c2, codes4=c4, codes8=c8,
        min2=min2, min4=min4, min8=min8,
        scale2=sc2, scale4=sc4, scale8=sc8,
        perm=perm,
        invperm=permutation.invperm.to(device=device),
        n_int2=n2, n_int4=n4, n_int8=n8,
        valid_tokens=int(t if valid_tokens is None else valid_tokens),
        group_size=group_size,
        n_groups=n_groups,
        shape=tuple(codes.shape),
        dtype=torch.bfloat16,
    )


def dequant_k_planes(page: PackedKPage) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantized K segments in permuted order: each ``[B, H, Tpad, n_max]``."""
    gs = page.group_size
    t_pad = page.n_groups * gs

    def _plane(packed, n_bits, mn, sc, max_n):
        codes = unpack_codes(packed, n_bits, n_elems=gs).float()
        hat = codes * sc.unsqueeze(-1) + mn.unsqueeze(-1)
        return hat.reshape(hat.shape[0], hat.shape[1], max_n, t_pad).transpose(-1, -2)

    k2 = _plane(page.codes2, 2, page.min2, page.scale2, int(page.n_int2.max()))
    k4 = _plane(page.codes4, 4, page.min4, page.scale4, int(page.n_int4.max()))
    k8 = _plane(page.codes8, 8, page.min8, page.scale8, int(page.n_int8.max()))
    return k2, k4, k8


def unpack_k_segments(page: PackedKPage, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Fake-quant K in original channel order, cropped to the original T."""
    k2, k4, k8 = dequant_k_planes(page)
    b, h, t_pad, _ = k2.shape
    d = page.perm.shape[-1]
    device = k2.device
    n2, n4, n8 = page.n_int2, page.n_int4, page.n_int8
    orig = torch.zeros((b, h, t_pad, d), dtype=k2.dtype, device=device)
    for hi in range(h):
        i2, i4, i8 = int(n2[hi]), int(n4[hi]), int(n8[hi])
        p = page.perm[hi]
        orig[:, hi, :, p[:i2]] = k2[:, hi, :, :i2]
        orig[:, hi, :, p[i2:i2 + i4]] = k4[:, hi, :, :i4]
        orig[:, hi, :, p[i2 + i4:i2 + i4 + i8]] = k8[:, hi, :, :i8]
    t = page.shape[2]
    return orig[:, :, :t, :].to(dtype or page.dtype)
