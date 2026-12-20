"""V tile split-plane packing. Independent of the K permutation."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .bitpack import pack_codes, unpack_codes
from ..contracts import uint16_to_tile_mask


def tile_plane_index(mask_u16: int, tile_id: int) -> tuple[int, int]:
    """Return ``(is_int4, rank_in_plane)`` using prefix popcount."""
    mask = int(mask_u16) & 0xFFFF
    rank4 = (mask & ((1 << tile_id) - 1)).bit_count()
    is_int4 = bool(mask & (1 << tile_id))
    rank = rank4 if is_int4 else tile_id - rank4
    return int(is_int4), int(rank)


def tile_id_grid() -> list[tuple[int, int, int]]:
    """Map linear tile_id 0..15 to (tok_group, ch_group)."""
    out = []
    for tg in range(4):
        for cg in range(4):
            out.append((tg * 4 + cg, tg, cg))
    return out


@dataclass
class PackedVPage:
    codes2: torch.Tensor
    codes4: torch.Tensor
    min2: torch.Tensor
    min4: torch.Tensor
    scale2: torch.Tensor
    scale4: torch.Tensor
    mask_u16: torch.Tensor
    wo_perm: torch.Tensor
    wo_invperm: torch.Tensor
    n_int4: int
    n_int2: int
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.bfloat16
    extra: dict = field(default_factory=dict)

    @property
    def payload_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.codes2, self.codes4,
            self.min2, self.min4,
            self.scale2, self.scale4,
            self.mask_u16,
        )

    def to(self, device):
        tensors = {}
        for name, value in self.__dict__.items():
            tensors[name] = value.to(device) if torch.is_tensor(value) else value
        return PackedVPage(**tensors)


def pack_v_planes(
    codes_sorted: torch.Tensor,
    minimum_sorted: torch.Tensor,
    scale_sorted: torch.Tensor,
    mask_u16: torch.Tensor,
    wo_perm: torch.Tensor,
    wo_invperm: torch.Tensor,
    *,
    n_int4_tiles: int = 4,
) -> PackedVPage:
    """``codes_sorted`` is ``[H, 4, 32, 4, 32]`` after W_O permutation.

    Planes store tiles in increasing tile_id order. No per-tile pointers.
    """
    h = codes_sorted.shape[0]
    device = codes_sorted.device
    n4 = n_int4_tiles
    n2 = 16 - n4
    flat_mask = uint16_to_tile_mask(mask_u16.to(device))
    c2 = torch.zeros((h, n2, 32, 32), dtype=torch.uint8, device=device)
    c4 = torch.zeros((h, n4, 32, 32), dtype=torch.uint8, device=device)
    m2 = torch.zeros((h, n2, 32), dtype=torch.float32, device=device)
    m4 = torch.zeros((h, n4, 32), dtype=torch.float32, device=device)
    s2 = torch.zeros_like(m2)
    s4 = torch.zeros_like(m4)
    for hi in range(h):
        r2 = r4 = 0
        for tile_id in range(16):
            tg, cg = divmod(tile_id, 4)
            codes = codes_sorted[hi, tg, :, cg, :]
            mn = minimum_sorted[hi, tg, :, cg]
            sc = scale_sorted[hi, tg, :, cg]
            if bool(flat_mask[hi, tile_id]):
                c4[hi, r4] = codes
                m4[hi, r4] = mn
                s4[hi, r4] = sc
                r4 += 1
            else:
                c2[hi, r2] = codes
                m2[hi, r2] = mn
                s2[hi, r2] = sc
                r2 += 1
        if r4 != n4 or r2 != n2:
            raise ValueError(f"head {hi}: expected {n4} INT4 tiles, got {r4}")
    return PackedVPage(
        codes2=pack_codes(c2, 2),
        codes4=pack_codes(c4, 4),
        min2=m2, min4=m4, scale2=s2, scale4=s4,
        mask_u16=mask_u16.to(device=device, dtype=torch.int64),
        wo_perm=wo_perm.to(device),
        wo_invperm=wo_invperm.to(device),
        n_int4=n4,
        n_int2=n2,
        shape=(1, h, 128, 128),
        dtype=torch.bfloat16,
    )


def unpack_v_planes(page: PackedVPage, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Dequant V in original channel order: ``[1, H, 128, 128]``."""
    h = page.codes2.shape[0]
    device = page.codes2.device
    hat2 = unpack_codes(page.codes2, 2, 32).float() * page.scale2.unsqueeze(-1) + page.min2.unsqueeze(-1)
    hat4 = unpack_codes(page.codes4, 4, 32).float() * page.scale4.unsqueeze(-1) + page.min4.unsqueeze(-1)
    sorted_v = torch.empty((h, 128, 128), dtype=torch.float32, device=device)
    for hi in range(h):
        r2 = r4 = 0
        mask = int(page.mask_u16[hi]) & 0xFFFF
        for tile_id in range(16):
            tg, cg = divmod(tile_id, 4)
            if mask & (1 << tile_id):
                tile = hat4[hi, r4]
                r4 += 1
            else:
                tile = hat2[hi, r2]
                r2 += 1
            sorted_v[hi, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32] = tile
    inv = page.wo_invperm.view(h, 1, 128).expand_as(sorted_v)
    orig = torch.gather(sorted_v, -1, inv)
    return orig.unsqueeze(0).to(dtype or page.dtype)


def scatter_v_tiles_sorted(page: PackedVPage) -> torch.Tensor:
    """Dequantized V in W_O-sorted channel order ``[H, 128, 128]`` float32."""
    h = page.codes2.shape[0]
    device = page.codes2.device
    hat2 = unpack_codes(page.codes2, 2, 32).float() * page.scale2.unsqueeze(-1) + page.min2.unsqueeze(-1)
    hat4 = unpack_codes(page.codes4, 4, 32).float() * page.scale4.unsqueeze(-1) + page.min4.unsqueeze(-1)
    sorted_v = torch.empty((h, 128, 128), dtype=torch.float32, device=device)
    for hi in range(h):
        r2 = r4 = 0
        mask = int(page.mask_u16[hi]) & 0xFFFF
        for tile_id in range(16):
            tg, cg = divmod(tile_id, 4)
            if mask & (1 << tile_id):
                tile = hat4[hi, r4]
                r4 += 1
            else:
                tile = hat2[hi, r2]
                r2 += 1
            sorted_v[hi, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32] = tile
    return sorted_v
