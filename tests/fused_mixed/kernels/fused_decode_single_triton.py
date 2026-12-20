"""Triton S2a page-scan. Each launch consumes one packed-and-dequantized page.

The full original BF16 cache is never materialized. Page K/V live only for the
duration of that page's online-softmax update.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fused_decode_single import _kv_index, _q_segments, _page_logits
from ..layout.k_segment_pack import dequant_k_planes
from ..layout.v_plane_pack import scatter_v_tiles_sorted


@triton.jit
def _online_page(
    Z, V, M, L, ACC, KEEP,
    T: tl.constexpr, D: tl.constexpr,
):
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
    l2 = alpha * l + tl.sum(p, 0)
    acc2 = alpha * acc + tl.sum(v * p[:, None], 0)
    tl.store(M + head, m2)
    tl.store(L + head, l2)
    tl.store(ACC + head * D + d, acc2)


def fused_decode_single_triton(query, k_pages, v_pages, **kwargs):
    valid_tokens = kwargs.get("valid_tokens")
    q = query.squeeze(-2) if query.ndim == 4 else query
    q = q.float()
    if q.device.type != "cuda":
        q = q.cuda()
    device = q.device
    k_pages = [p.to(device) if hasattr(p, "to") else p for p in k_pages]
    v_pages = [p.to(device) if hasattr(p, "to") else p for p in v_pages]
    b, hq, d = q.shape
    hkv = k_pages[0].perm.shape[0]
    kv_index = _kv_index(hq, hkv, device)
    scale = d ** -0.5
    q2, q4, q8 = _q_segments(q, k_pages[0], kv_index)
    m = torch.full((b * hq,), -float("inf"), device=device)
    l = torch.zeros((b * hq,), device=device)
    acc = torch.zeros((b * hq, d), device=device)
    consumed = 0
    total = sum(p.valid_tokens for p in k_pages)
    if valid_tokens is None:
        valid_tokens = total
    for kp, vp in zip(k_pages, v_pages):
        keep = max(0, min(kp.valid_tokens, valid_tokens - consumed))
        if keep <= 0:
            break
        k2, k4, k8 = dequant_k_planes(kp)
        z = _page_logits(
            q2, q4, q8,
            k2.float().to(device), k4.float().to(device), k8.float().to(device),
            kv_index, scale,
        )
        t_pad = z.shape[-1]
        z_pad = torch.full((b, hq, t_pad), float("-inf"), device=device, dtype=torch.float32)
        z_pad[..., :keep] = z[..., :keep]
        v_sorted = scatter_v_tiles_sorted(vp)
        v_orig = torch.gather(
            v_sorted, -1, vp.wo_invperm.view(hkv, 1, d).expand(-1, v_sorted.shape[1], d)
        )
        v_q = v_orig.unsqueeze(0).expand(b, -1, -1, -1)[:, kv_index].float().to(device)
        v_pad = torch.zeros((b, hq, t_pad, d), device=device, dtype=torch.float32)
        v_pad[:, :, :keep] = v_q[:, :, :keep]
        _online_page[(b * hq,)](
            z_pad.reshape(b * hq, t_pad).contiguous(),
            v_pad.reshape(b * hq, t_pad, d).contiguous(),
            m, l, acc, keep, t_pad, d, num_warps=4,
        )
        consumed += kp.valid_tokens
    out = (acc / l.clamp_min(1e-30).unsqueeze(-1)).view(b, hq, d)
    return out.to(query.device).unsqueeze(-2)
