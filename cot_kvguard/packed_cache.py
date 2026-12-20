"""Reference packed KV pages.

This module deliberately has no model hooks.  It provides a safe storage
boundary for later CUDA kernels: callers can pack a page, retain its metadata,
and decode it to the exact fake-quantized BF16 tensor before attention.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from .quant_ops import pack_affine_last_dim, unpack_affine_last_dim
from .quant_ops import quantize_k_time_grouped


@dataclass
class PackedPage:
    codes: torch.Tensor
    minimum: torch.Tensor
    scale: torch.Tensor
    shape: tuple[int, ...]
    bits: int
    group_size: int
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return self.codes.numel() + self.minimum.numel() * 4 + self.scale.numel() * 4

    def decode(self, device: torch.device | str | None = None) -> torch.Tensor:
        codes = self.codes if device is None else self.codes.to(device)
        minimum = self.minimum if device is None else self.minimum.to(device)
        scale = self.scale if device is None else self.scale.to(device)
        return unpack_affine_last_dim(
            codes, minimum, scale, self.shape, self.bits, self.group_size, self.dtype
        )


@dataclass
class PackedVTilePage:
    """Sixteen 32x32 V tiles with per-tile INT2/INT4 precision."""
    tiles: list[PackedPage]
    tile_bits: torch.Tensor
    shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tiles) + self.tile_bits.numel()

    def decode(self) -> torch.Tensor:
        b, h, t, d = self.shape
        out = torch.empty(self.shape, device=self.tiles[0].codes.device, dtype=self.tiles[0].dtype)
        i = 0
        for hg in range(h):
            for tg in range(4):
                for cg in range(4):
                    out[:, hg, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32] = self.tiles[i].decode()
                    i += 1
        return out

    def cuda_buffers(self):
        device = self.tiles[0].codes.device
        h = self.tile_bits.shape[0]
        codes = torch.zeros((h, 4, 4, 32, 16), dtype=torch.uint8, device=device)
        mins = torch.empty((h, 4, 4, 32), dtype=torch.float32, device=device)
        scales = torch.empty_like(mins)
        i = 0
        for hi in range(h):
            for tg in range(4):
                for cg in range(4):
                    tile = self.tiles[i]
                    nbytes = tile.codes.shape[-1]
                    codes[hi, tg, cg, :, :nbytes].copy_(tile.codes.reshape(32, nbytes))
                    mins[hi, tg, cg] = tile.minimum.reshape(-1)
                    scales[hi, tg, cg] = tile.scale.reshape(-1)
                    i += 1
        return codes, mins, scales, self.tile_bits


@dataclass
class PackedKMixedPage:
    codes: torch.Tensor       # [H,D,G,32] (max INT8 footprint)
    minimum: torch.Tensor     # [H,D,G]
    scale: torch.Tensor       # [H,D,G]
    bits: torch.Tensor        # [H,D]
    shape: tuple[int, ...]

    def cuda_buffers(self):
        # Already in the native [H,D,G,32] layout. Repacking used to perform
        # H*D .item() synchronizations and allocate an identical buffer.
        return self.codes, self.minimum, self.scale, self.bits

    def decode(self) -> torch.Tensor:
        b, h, t, d = self.shape
        out = torch.empty(self.shape, device=self.codes.device, dtype=torch.bfloat16)
        for hi in range(h):
            for di in range(d):
                bit = int(self.bits[hi, di].item())
                per = 8 // bit
                raw = self.codes[hi, di, :, :32 // per]
                shifts = torch.arange(per, device=raw.device, dtype=torch.uint8) * bit
                vals = ((raw[..., None] >> shifts) & ((1 << bit) - 1)).reshape(-1, 32)
                vals = vals.float() * self.scale[hi, di, :, None] + self.minimum[hi, di, :, None]
                out[0, hi, :, di] = vals.reshape(-1)[:t].to(out.dtype)
        return out


def pack_k_mixed_page(x: torch.Tensor, channel_bits: torch.Tensor, group_size: int = 32) -> PackedKMixedPage:
    """Pack K with per-channel tier while preserving token-axis grouping."""
    if x.shape[0] != 1 or x.shape[-2] % group_size or tuple(channel_bits.shape) != (x.shape[1], x.shape[-1]):
        raise ValueError("expected K [1,H,T,D] and channel_bits [H,D]")
    _, h, t, d = x.shape
    g = t // group_size
    codes = torch.zeros((h, d, g, 32), dtype=torch.uint8, device=x.device)
    minimum = torch.empty((h, d, g), dtype=torch.float32, device=x.device)
    scale = torch.empty_like(minimum)
    for hi in range(h):
        for di in range(d):
            bit = int(channel_bits[hi, di].item())
            page = pack_affine_last_dim(x[0, hi, :, di].reshape(1, t), bit, group_size)
            c, mn, sc, _ = page
            codes[hi, di, :, :c.shape[-1]] = c.reshape(g, -1)
            minimum[hi, di] = mn.reshape(-1)
            scale[hi, di] = sc.reshape(-1)
    return PackedKMixedPage(codes, minimum, scale, channel_bits.to(torch.uint8), tuple(x.shape))


def channel_bits_from_scores(scores: torch.Tensor, tier_counts: tuple[int, int, int]) -> torch.Tensor:
    """Build the exact tier map once, using the reference ranking order."""
    fp16, int4, _ = tier_counts
    ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)
    bits = torch.full_like(scores, 2, dtype=torch.uint8)
    if int4:
        bits.scatter_(-1, ranked[:, fp16:fp16 + int4], 4)
    if fp16:
        bits.scatter_(-1, ranked[:, :fp16], 8)
    return bits

def pack_page(x: torch.Tensor, bits: int, group_size: int = 32) -> PackedPage:
    codes, minimum, scale, shape = pack_affine_last_dim(x, bits, group_size)
    return PackedPage(codes, minimum.float(), scale.float(), shape, bits, group_size, x.dtype)


def pack_k_time_page(x: torch.Tensor, bits: int, group_size: int = 32) -> PackedPage:
    """Pack K with the algorithm's original token-axis grouping.

    ``x`` is ``[B, H_kv, T, D]``.  The packed affine groups are formed over T
    independently for every channel, exactly as ``quantize_k_time_grouped``;
    this function is the safe bridge for the future native K kernel.
    """
    if x.shape[-2] % group_size:
        raise ValueError("K page length must be divisible by group_size")
    y = x.transpose(-1, -2).contiguous()
    packed, minimum, scale, shape = pack_affine_last_dim(y, bits, group_size)
    return PackedPage(packed, minimum.float(), scale.float(), shape, bits, group_size, x.dtype)


def unpack_k_time_page(page: PackedPage) -> torch.Tensor:
    y = page.decode()
    return y.transpose(-1, -2).contiguous()


def pack_v_tile_page(x: torch.Tensor, tile_bits: torch.Tensor) -> PackedVTilePage:
    """Pack V using the algorithm's fixed 4x4 tile partition.

    ``tile_bits`` is ``[H_kv, 4, 4]`` and must contain only 2 or 4. The input
    is expected to already be the algorithm's fake-quantized V page; packing
    is checked separately against that reference.
    """
    if tuple(x.shape[-2:]) != (128, 128) or tuple(tile_bits.shape) != (x.shape[1], 4, 4):
        raise ValueError("V tile pages must be [B,H,128,128] with [H,4,4] bits")
    tiles = []
    for hg in range(x.shape[1]):
        for tg in range(4):
            for cg in range(4):
                bits = int(tile_bits[hg, tg, cg].item())
                if bits not in (2, 4):
                    raise ValueError("V tile bits must be 2 or 4")
                tiles.append(pack_page(x[:, hg:hg + 1, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32], bits, 32))
    return PackedVTilePage(tiles, tile_bits.to(x.device, dtype=torch.uint8), tuple(x.shape))


def packed_sdpa(
    query: torch.Tensor,
    key_page: PackedPage,
    value_page: PackedPage,
    *,
    causal: bool = False,
    backend: str = "torch",
) -> torch.Tensor:
    """Reference packed-KV attention path.

    ``query`` is ``[B, H, Tq, D]`` and pages decode to that same layout.  This
    intentionally uses PyTorch SDPA after decode; it is a correctness bridge
    for the future fused CUDA implementation, not the final performance path.
    """
    import torch.nn.functional as F

    if backend == "triton" and query.shape[-2] == 1 and not causal:
        from .kernels.packed_decode import fused_decode
        return fused_decode(query, key_page, value_page).unsqueeze(-2)
    if backend == "cuda" and query.shape[-2] == 1 and not causal:
        from .kernels.cuda_backend import cuda_decode
        return cuda_decode(query, key_page, value_page).unsqueeze(-2)
    key = key_page.decode(device=query.device)
    value = value_page.decode(device=query.device)
    return F.scaled_dot_product_attention(
        query, key, value, is_causal=causal,
        enable_gqa=(query.shape[1] != key.shape[1]),
    )

