"""S2a: one CTA per (batch, query_head), page scan, packed K/V, no full-sequence BF16 KV."""
from __future__ import annotations

import torch

from ..layout.k_segment_pack import PackedKPage, dequant_k_planes
from ..layout.v_plane_pack import PackedVPage, scatter_v_tiles_sorted


def _kv_index(n_q: int, n_kv: int, device) -> torch.Tensor:
    if n_q % n_kv:
        raise ValueError("GQA requires Hq divisible by Hkv")
    g = n_q // n_kv
    return torch.arange(n_q, device=device) // g


def _q_segments(q: torch.Tensor, page: PackedKPage, kv_index: torch.Tensor):
    """Split RoPE-Q into INT2/4/8 groups using the KV-head permutation."""
    b, hq, d = q.shape
    perm = page.perm[kv_index]
    q_perm = q.gather(-1, perm.view(1, hq, d).expand(b, hq, d))
    n2 = page.n_int2[kv_index]
    n4 = page.n_int4[kv_index]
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


def _page_logits(q2, q4, q8, k2, k4, k8, kv_index, scale: float) -> torch.Tensor:
    """Z = Q2 K2^T + Q4 K4^T + Q8 K8^T. k* is [B, Hkv, T, n]."""
    z = torch.matmul(q2.unsqueeze(-2), k2[:, kv_index].transpose(-1, -2)).squeeze(-2)
    z = z + torch.matmul(q4.unsqueeze(-2), k4[:, kv_index].transpose(-1, -2)).squeeze(-2)
    z = z + torch.matmul(q8.unsqueeze(-2), k8[:, kv_index].transpose(-1, -2)).squeeze(-2)
    return z * scale


def _online_update(m, l, acc, z, v_orig):
    m_new = torch.maximum(m, z.amax(dim=-1))
    alpha = torch.where(l > 0, torch.exp(m - m_new), torch.zeros_like(l))
    p = torch.exp(z - m_new.unsqueeze(-1))
    l = alpha * l + p.sum(dim=-1)
    acc = alpha.unsqueeze(-1) * acc + torch.matmul(p.unsqueeze(-2), v_orig).squeeze(-2)
    return m_new, l, acc


def _repeat_kv(x: torch.Tensor, hq: int, hkv: int) -> torch.Tensor:
    if x.shape[1] == hq:
        return x
    return x.repeat_interleave(hq // hkv, dim=1)


def fused_decode_single_torch(
    query: torch.Tensor,
    k_pages: list[PackedKPage],
    v_pages: list[PackedVPage],
    *,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    valid_tokens: int | None = None,
) -> torch.Tensor:
    """Page-scan online softmax. Query is ``[B, Hq, 1, D]`` or ``[B, Hq, D]``."""
    if query.ndim == 4:
        if query.shape[-2] != 1:
            raise ValueError("S2a decode expects Tq=1")
        q = query.squeeze(-2)
    else:
        q = query
    q = q.float()
    b, hq, d = q.shape
    device = q.device
    hkv = k_pages[0].perm.shape[0]
    kv_index = _kv_index(hq, hkv, device)
    scale = d ** -0.5
    q2, q4, q8 = _q_segments(q, k_pages[0], kv_index)

    m = torch.full((b, hq), -float("inf"), device=device, dtype=torch.float32)
    l = torch.zeros((b, hq), device=device, dtype=torch.float32)
    acc = torch.zeros((b, hq, d), device=device, dtype=torch.float32)
    consumed = 0
    total = sum(p.valid_tokens for p in k_pages)
    if sink_k is not None:
        total += sink_k.shape[-2]
    if valid_tokens is None:
        valid_tokens = total

    if sink_k is not None:
        assert sink_v is not None
        sk = _repeat_kv(sink_k.float(), hq, sink_k.shape[1])
        sv = _repeat_kv(sink_v.float(), hq, sink_v.shape[1])
        tok = sk.shape[-2]
        keep = max(0, min(tok, valid_tokens - consumed))
        if keep > 0:
            z = torch.matmul(q.unsqueeze(-2), sk[:, :, :keep].transpose(-1, -2)).squeeze(-2) * scale
            m, l, acc = _online_update(m, l, acc, z, sv[:, :, :keep])
        consumed += tok

    for kp, vp in zip(k_pages, v_pages):
        keep = max(0, min(kp.valid_tokens, valid_tokens - consumed))
        if keep <= 0:
            break
        k2, k4, k8 = dequant_k_planes(kp)
        z = _page_logits(q2, q4, q8, k2.float(), k4.float(), k8.float(), kv_index, scale)
        z = z[..., :keep]
        v_sorted = scatter_v_tiles_sorted(vp)
        v_orig = torch.gather(
            v_sorted, -1, vp.wo_invperm.view(hkv, 1, d).expand(-1, v_sorted.shape[1], d)
        )
        v_q = v_orig.unsqueeze(0).expand(b, -1, -1, -1)[:, kv_index, :keep, :].float()
        m, l, acc = _online_update(m, l, acc, z, v_q)
        consumed += kp.valid_tokens

    return (acc / l.clamp_min(1e-30).unsqueeze(-1)).unsqueeze(-2)


def fused_decode_single(query, k_pages, v_pages, **kwargs):
    backend = kwargs.pop("backend", "torch")
    if backend == "triton":
        from .fused_decode_single_triton import fused_decode_single_triton
        return fused_decode_single_triton(query, k_pages, v_pages, **kwargs)
    return fused_decode_single_torch(query, k_pages, v_pages, **kwargs)
