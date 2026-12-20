"""S2b Split-KV fused attention. Grid conceptually (batch, query_head, split)."""
from __future__ import annotations

import math

import torch

from .fused_decode_single import _kv_index, _page_logits, _q_segments, fused_decode_single_torch
from .merge_split import merge_split_partials
from ..layout.k_segment_pack import PackedKPage, dequant_k_planes
from ..layout.v_plane_pack import PackedVPage, scatter_v_tiles_sorted


SPLIT_CANDIDATES = (1, 2, 4, 8, 16, 32)


def choose_splits(n_pages: int, requested: int | None = None) -> int:
    if n_pages < 1:
        return 1
    if requested is None:
        requested = min(8, n_pages)
    return max(1, min(int(requested), n_pages))


def fused_decode_split_torch(
    query: torch.Tensor,
    k_pages: list[PackedKPage],
    v_pages: list[PackedVPage],
    *,
    n_splits: int | None = None,
    valid_tokens: int | None = None,
) -> torch.Tensor:
    n_pages = len(k_pages)
    splits = choose_splits(n_pages, n_splits)
    if splits == 1:
        return fused_decode_single_torch(query, k_pages, v_pages, valid_tokens=valid_tokens)

    if query.ndim == 4:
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

    pages_per = math.ceil(n_pages / splits)
    partial_m = torch.full((b, hq, splits), -float("inf"), device=device)
    partial_l = torch.zeros((b, hq, splits), device=device)
    partial_acc = torch.zeros((b, hq, splits, d), device=device)

    token_prefix = [0]
    for p in k_pages:
        token_prefix.append(token_prefix[-1] + p.valid_tokens)
    total = token_prefix[-1]
    if valid_tokens is None:
        valid_tokens = total

    for s in range(splits):
        start = s * pages_per
        end = min(n_pages, (s + 1) * pages_per)
        if start >= end:
            continue
        m = torch.full((b, hq), -float("inf"), device=device)
        l = torch.zeros((b, hq), device=device)
        acc = torch.zeros((b, hq, d), device=device)
        for pi in range(start, end):
            kp, vp = k_pages[pi], v_pages[pi]
            k2, k4, k8 = dequant_k_planes(kp)
            z = _page_logits(q2, q4, q8, k2.float(), k4.float(), k8.float(), kv_index, scale)
            t_page = kp.valid_tokens
            abs_start = token_prefix[pi]
            keep = max(0, min(t_page, valid_tokens - abs_start))
            if keep <= 0:
                z = z.clone()
                z[:] = float("-inf")
            elif keep < z.shape[-1]:
                z = z.clone()
                z[..., keep:] = float("-inf")
            elif t_page < z.shape[-1]:
                z = z.clone()
                z[..., t_page:] = float("-inf")
            v_sorted = scatter_v_tiles_sorted(vp)
            v_orig = torch.gather(
                v_sorted, -1, vp.wo_invperm.view(hkv, 1, d).expand(-1, v_sorted.shape[1], d)
            )
            v_orig = v_orig.unsqueeze(0).expand(b, -1, -1, -1)[:, kv_index]
            t_use = min(z.shape[-1], v_orig.shape[2], keep if keep > 0 else 0)
            if t_use <= 0:
                continue
            z_use = z[..., :t_use]
            m_new = torch.maximum(m, z_use.amax(dim=-1))
            alpha = torch.where(l > 0, torch.exp(m - m_new), torch.zeros_like(l))
            p = torch.exp(z_use - m_new.unsqueeze(-1))
            l = alpha * l + p.sum(dim=-1)
            acc = alpha.unsqueeze(-1) * acc + torch.matmul(p.unsqueeze(-2), v_orig[:, :, :t_use].float()).squeeze(-2)
            m = m_new
        partial_m[:, :, s] = m
        partial_l[:, :, s] = l
        partial_acc[:, :, s] = acc

    out = merge_split_partials(partial_m, partial_l, partial_acc)
    return out.unsqueeze(-2)


def fused_decode_split(query, k_pages, v_pages, **kwargs):
    backend = kwargs.pop("backend", "torch")
    if backend == "triton":
        try:
            from .fused_decode_split_triton import fused_decode_split_triton
            return fused_decode_split_triton(query, k_pages, v_pages, **kwargs)
        except Exception:
            pass
    return fused_decode_split_torch(query, k_pages, v_pages, **kwargs)
