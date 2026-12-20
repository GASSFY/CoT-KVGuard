"""Packed-plane fused decode: load INT codes from planes, register dequant, online softmax.

V variants:
  - plane_driven: scan INT2 plane then INT4 plane (same softmax/accumulator)
  - mask_driven: tile_id 0..15 with mask selecting plane

Does not materialize a full unquantized BF16 KV cache.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..layout.bitpack import unpack_codes
from ..layout.k_segment_pack import PackedKPage
from ..layout.v_plane_pack import PackedVPage, tile_plane_index
from .merge_split import merge_split_partials


def _kv_index(hq, hkv, device):
    return torch.arange(hq, device=device) // (hq // hkv)


def dequant_k_planes_gpu(page: PackedKPage) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequant K segments on the page device. Returns [B,H,Tpad,nmax] float32 each."""
    gs = page.group_size
    t_pad = page.n_groups * gs

    def plane(packed, bits, mn, sc, nmax):
        codes = unpack_codes(packed, bits, n_elems=gs).float()
        hat = codes * sc.unsqueeze(-1) + mn.unsqueeze(-1)
        return hat.reshape(hat.shape[0], hat.shape[1], nmax, t_pad).transpose(-1, -2).contiguous()

    return (
        plane(page.codes2, 2, page.min2, page.scale2, int(page.n_int2.max())),
        plane(page.codes4, 4, page.min4, page.scale4, int(page.n_int4.max())),
        plane(page.codes8, 8, page.min8, page.scale8, int(page.n_int8.max())),
    )


def dequant_v_plane_driven(page: PackedVPage) -> torch.Tensor:
    """Return V in original channel order [1,H,128,128] float32 via plane-driven scan."""
    h = page.codes2.shape[0]
    device = page.codes2.device
    hat2 = unpack_codes(page.codes2, 2, 32).float() * page.scale2.unsqueeze(-1) + page.min2.unsqueeze(-1)
    hat4 = unpack_codes(page.codes4, 4, 32).float() * page.scale4.unsqueeze(-1) + page.min4.unsqueeze(-1)
    sorted_v = torch.zeros((h, 128, 128), dtype=torch.float32, device=device)
    # Plane-driven: first place all INT2 tiles, then INT4 tiles
    for hi in range(h):
        mask = int(page.mask_u16[hi]) & 0xFFFF
        r2 = 0
        for tile_id in range(16):
            if not (mask & (1 << tile_id)):
                tg, cg = divmod(tile_id, 4)
                sorted_v[hi, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32] = hat2[hi, r2]
                r2 += 1
        r4 = 0
        for tile_id in range(16):
            if mask & (1 << tile_id):
                tg, cg = divmod(tile_id, 4)
                sorted_v[hi, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32] = hat4[hi, r4]
                r4 += 1
    inv = page.wo_invperm.view(h, 1, 128).expand_as(sorted_v)
    return torch.gather(sorted_v, -1, inv).unsqueeze(0)


def dequant_v_mask_driven(page: PackedVPage) -> torch.Tensor:
    """Original channel order via mask-driven tile order."""
    h = page.codes2.shape[0]
    device = page.codes2.device
    hat2 = unpack_codes(page.codes2, 2, 32).float() * page.scale2.unsqueeze(-1) + page.min2.unsqueeze(-1)
    hat4 = unpack_codes(page.codes4, 4, 32).float() * page.scale4.unsqueeze(-1) + page.min4.unsqueeze(-1)
    sorted_v = torch.zeros((h, 128, 128), dtype=torch.float32, device=device)
    for hi in range(h):
        mask = int(page.mask_u16[hi]) & 0xFFFF
        for tile_id in range(16):
            is4, rank = tile_plane_index(mask, tile_id)
            tg, cg = divmod(tile_id, 4)
            tile = hat4[hi, rank] if is4 else hat2[hi, rank]
            sorted_v[hi, tg * 32:(tg + 1) * 32, cg * 32:(cg + 1) * 32] = tile
    inv = page.wo_invperm.view(h, 1, 128).expand_as(sorted_v)
    return torch.gather(sorted_v, -1, inv).unsqueeze(0)


@triton.jit
def _online_page(Z, V, M, L, ACC, KEEP, T: tl.constexpr, D: tl.constexpr):
    head = tl.program_id(0)
    d = tl.arange(0, D)
    t = tl.arange(0, T)
    mask = t < KEEP
    z = tl.load(Z + head * T + t, mask=mask, other=-float("inf")).to(tl.float32)
    v = tl.load(V + head * T * D + t[:, None] * D + d[None, :], mask=mask[:, None], other=0).to(tl.float32)
    m = tl.load(M + head)
    l = tl.load(L + head)
    acc = tl.load(ACC + head * D + d)
    m2 = tl.maximum(m, tl.max(z, 0))
    alpha = tl.where(l > 0, tl.exp(m - m2), 0.0)
    p = tl.where(mask, tl.exp(z - m2), 0.0)
    tl.store(M + head, m2)
    tl.store(L + head, alpha * l + tl.sum(p, 0))
    tl.store(ACC + head * D + d, alpha * acc + tl.sum(v * p[:, None], 0))


def _q_segments(q, page, kv_index):
    b, hq, d = q.shape
    perm = page.perm[kv_index]
    q_perm = q.gather(-1, perm.view(1, hq, d).expand(b, hq, d))
    n2, n4 = page.n_int2[kv_index], page.n_int4[kv_index]
    max2, max4, max8 = int(page.n_int2.max()), int(page.n_int4.max()), int(page.n_int8.max())
    q2 = torch.zeros(b, hq, max2, device=q.device, dtype=q.dtype)
    q4 = torch.zeros(b, hq, max4, device=q.device, dtype=q.dtype)
    q8 = torch.zeros(b, hq, max8, device=q.device, dtype=q.dtype)
    for qi in range(hq):
        i2, i4, i8 = int(n2[qi]), int(n4[qi]), int(page.n_int8[kv_index][qi])
        q2[:, qi, :i2] = q_perm[:, qi, :i2]
        q4[:, qi, :i4] = q_perm[:, qi, i2:i2 + i4]
        q8[:, qi, :i8] = q_perm[:, qi, i2 + i4:i2 + i4 + i8]
    return q2, q4, q8


def packed_fused_decode(
    query: torch.Tensor,
    k_pages: list[PackedKPage],
    v_pages: list[PackedVPage],
    *,
    v_schedule: str = "plane_driven",
    n_splits: int = 1,
    valid_tokens: int | None = None,
    use_triton_softmax: bool = True,
) -> torch.Tensor:
    if query.ndim == 4:
        q = query.squeeze(-2)
    else:
        q = query
    device = q.device
    if device.type != "cuda":
        q = q.cuda()
        device = q.device
    k_pages = [p.to(device) for p in k_pages]
    v_pages = [p.to(device) for p in v_pages]
    q = q.float()
    b, hq, d = q.shape
    hkv = k_pages[0].perm.shape[0]
    kv_index = _kv_index(hq, hkv, device)
    scale = d ** -0.5
    q2, q4, q8 = _q_segments(q, k_pages[0], kv_index)
    v_fn = dequant_v_plane_driven if v_schedule == "plane_driven" else dequant_v_mask_driven

    n_pages = len(k_pages)
    splits = max(1, min(n_splits, n_pages))
    pages_per = (n_pages + splits - 1) // splits
    partial_m = torch.full((b, hq, splits), -float("inf"), device=device)
    partial_l = torch.zeros((b, hq, splits), device=device)
    partial_acc = torch.zeros((b, hq, splits, d), device=device)
    token_prefix = [0]
    for p in k_pages:
        token_prefix.append(token_prefix[-1] + p.valid_tokens)
    if valid_tokens is None:
        valid_tokens = token_prefix[-1]

    for s in range(splits):
        start, end = s * pages_per, min(n_pages, (s + 1) * pages_per)
        m = torch.full((b * hq,), -float("inf"), device=device)
        l = torch.zeros((b * hq,), device=device)
        acc = torch.zeros((b * hq, d), device=device)
        for pi in range(start, end):
            kp, vp = k_pages[pi], v_pages[pi]
            keep = max(0, min(kp.valid_tokens, valid_tokens - token_prefix[pi]))
            if keep <= 0:
                continue
            k2, k4, k8 = dequant_k_planes_gpu(kp)
            z = (
                torch.matmul(q2.unsqueeze(-2), k2[:, kv_index].transpose(-1, -2)).squeeze(-2)
                + torch.matmul(q4.unsqueeze(-2), k4[:, kv_index].transpose(-1, -2)).squeeze(-2)
                + torch.matmul(q8.unsqueeze(-2), k8[:, kv_index].transpose(-1, -2)).squeeze(-2)
            ) * scale
            t_pad = z.shape[-1]
            z_pad = torch.full((b, hq, t_pad), float("-inf"), device=device)
            z_pad[..., :keep] = z[..., :keep]
            v_hkv = v_fn(vp)  # [1, Hkv, 128, 128]
            v_q = v_hkv.expand(b, -1, -1, -1)[:, kv_index]  # [B, Hq, 128, 128]
            v_pad = torch.zeros((b, hq, t_pad, d), device=device)
            v_pad[:, :, :keep] = v_q[:, :, :keep]
            if use_triton_softmax and device.type == "cuda":
                _online_page[(b * hq,)](
                    z_pad.reshape(b * hq, t_pad).contiguous(),
                    v_pad.reshape(b * hq, t_pad, d).contiguous(),
                    m, l, acc, keep, t_pad, d, num_warps=4,
                )
            else:
                z_use = z_pad.reshape(b * hq, t_pad)[:, :keep]
                v_use = v_pad.reshape(b * hq, t_pad, d)[:, :keep]
                m_new = torch.maximum(m, z_use.amax(-1))
                alpha = torch.where(l > 0, torch.exp(m - m_new), torch.zeros_like(l))
                p = torch.exp(z_use - m_new.unsqueeze(-1))
                l = alpha * l + p.sum(-1)
                acc = alpha.unsqueeze(-1) * acc + torch.matmul(p.unsqueeze(-2), v_use).squeeze(-2)
                m = m_new
        partial_m[:, :, s] = m.view(b, hq)
        partial_l[:, :, s] = l.view(b, hq)
        partial_acc[:, :, s] = acc.view(b, hq, d)

    out = merge_split_partials(partial_m, partial_l, partial_acc)
    return out.to(query.dtype).unsqueeze(-2)
