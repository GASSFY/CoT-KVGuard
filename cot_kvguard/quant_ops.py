"""Quantization primitives and heterogeneous channel/token/head allocators for KV-try.

All K/V fake-quantizers strictly match the asymmetric group quantization used in
KIVI / MixKVQ / LogitFill:
  - K is grouped along the token/time axis (group_size=32 by default).
  - V is grouped along the feature/channel axis per token (group_size=32 by default),
    unless a channel-heterogeneous or token-heterogeneous V scheme is tested.
"""
from __future__ import annotations

from math import floor
import torch


def pack_affine_last_dim(
    x: torch.Tensor, n_bits: int, group_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Pack an asymmetric affine quantization along the last dimension.

    This is the loss-audited storage primitive for the first systems pass.  It
    stores integer codes plus FP32 ``min``/``scale`` metadata; no attention
    kernel uses it yet.  Keeping this reference implementation separate from
    the eventual CUDA kernel makes numerical regressions easy to detect.
    """
    if n_bits not in (2, 4, 8):
        raise ValueError("n_bits must be 2, 4, or 8")
    shape = tuple(x.shape)
    d = shape[-1]
    groups = (d + group_size - 1) // group_size
    flat = x.float().reshape(-1, d)
    padded = torch.nn.functional.pad(flat, (0, groups * group_size - d), mode="replicate")
    grouped = padded.reshape(-1, groups, group_size)
    qmax = float((1 << n_bits) - 1)
    mn = grouped.amin(dim=-1)
    scale = torch.clamp((grouped.amax(dim=-1) - mn) / qmax, min=1e-6)
    codes = torch.round((grouped - mn[..., None]) / scale[..., None]).clamp(0, qmax).to(torch.uint8)
    if n_bits == 8:
        packed = codes
    else:
        per_byte = 8 // n_bits
        packed = codes.reshape(-1, groups, group_size // per_byte, per_byte)
        shifts = (torch.arange(per_byte, device=x.device, dtype=torch.uint8) * n_bits)
        packed = (packed << shifts).sum(dim=-1).to(torch.uint8)
    return packed, mn.reshape(-1, groups), scale.reshape(-1, groups), shape


def unpack_affine_last_dim(
    packed: torch.Tensor,
    mn: torch.Tensor,
    scale: torch.Tensor,
    shape: tuple[int, ...],
    n_bits: int,
    group_size: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode :func:`pack_affine_last_dim` without changing quantization math."""
    if n_bits not in (2, 4, 8):
        raise ValueError("n_bits must be 2, 4, or 8")
    d = shape[-1]
    groups = (d + group_size - 1) // group_size
    if n_bits == 8:
        codes = packed.reshape(-1, groups * group_size)
    else:
        per_byte = 8 // n_bits
        shifts = torch.arange(per_byte, device=packed.device, dtype=torch.uint8) * n_bits
        codes = ((packed[..., None] >> shifts) & ((1 << n_bits) - 1)).reshape(-1, groups * group_size)
    deq = codes.float() * scale.reshape(-1, groups).repeat_interleave(group_size, dim=-1)
    deq = deq + mn.reshape(-1, groups).repeat_interleave(group_size, dim=-1)
    return deq[..., :d].reshape(shape).to(dtype)


def allocate_tier_counts(
    num_channels: int,
    fp16_ratio: float = 0.03125,
    int4_ratio: float = 0.2578125,
    int2_ratio: float = 0.7109375,
) -> tuple[int, int, int]:
    """Exact tier count allocation matching MixKVQ 2.48-bit budget.
    For head_dim=128 with default ratios: fp16=4, int4=33, int2=91 -> avg K bits =
    (4*16 + 33*4 + 91*2)/128 = 378/128 = 2.953125 data bits; paired with INT2 V -> ~2.48 avg KV bits.
    """
    total = fp16_ratio + int4_ratio + int2_ratio
    ratios = [fp16_ratio / total, int4_ratio / total, int2_ratio / total]
    quotas = [r * num_channels for r in ratios]
    counts = [floor(q) for q in quotas]
    rem = num_channels - sum(counts)
    order = sorted(range(3), key=lambda i: (-(quotas[i] - counts[i]), i))
    for idx in order[:rem]:
        counts[idx] += 1
    return counts[0], counts[1], counts[2]


def fake_quant_last_dim(x: torch.Tensor, n_bits: int, group_size: int = 32) -> torch.Tensor:
    """Asymmetric min-max fake quantization along the last dimension."""
    if n_bits >= 16:
        return x
    from .kernels.runtime import enabled
    if enabled() and x.is_cuda and group_size in (16, 32, 64, 128) and x.shape[-1] % group_size == 0:
        from .kernels.fused_quant import last_dim
        return last_dim(x, n_bits, group_size)
    orig_shape = x.shape
    orig_dtype = x.dtype
    d = orig_shape[-1]
    if d % group_size != 0:
        pad = group_size - (d % group_size)
        x_2d = x.float().reshape(-1, d)
        x_pad = torch.nn.functional.pad(x_2d.unsqueeze(1), (0, pad), mode="replicate").squeeze(1)
        flat = x_pad.reshape(-1, group_size)
    else:
        pad = 0
        flat = x.float().reshape(-1, group_size)

    qmax = float((1 << n_bits) - 1)
    mn = flat.amin(dim=1, keepdim=True)
    mx = flat.amax(dim=1, keepdim=True)
    scale = torch.clamp((mx - mn) / qmax, min=1e-6)
    code = torch.round((flat - mn) / scale).clamp(0.0, qmax)
    deq = code * scale + mn
    if pad > 0:
        deq = deq.reshape(*orig_shape[:-1], d + pad)[..., :d]
    else:
        deq = deq.reshape(orig_shape)
    return deq.to(orig_dtype)


def quantize_k_time_grouped(k_slice: torch.Tensor, n_bits: int, group_size: int = 32) -> torch.Tensor:
    """k_slice: [B, H_kv, T_page, D], grouped along T_page."""
    if n_bits >= 16:
        return k_slice
    return fake_quant_last_dim(k_slice.transpose(-1, -2), n_bits, group_size).transpose(-1, -2)


def quantize_k_hetero_channels(
    k_slice: torch.Tensor,
    scores: torch.Tensor,
    group_size: int = 32,
    tier_counts: tuple[int, int, int] = (4, 33, 91),
) -> torch.Tensor:
    """Quantize K [1, H_kv, T_page, D] using per-(head, channel) sensitivity scores [H_kv, D].
    Top c_fp16 channels -> BF16; next c_int4 -> INT4; remaining c_int2 -> INT2.
    """
    c_fp16, c_int4, _ = tier_counts
    h_kv, d = scores.shape
    ranked = torch.argsort(scores, dim=-1, descending=True)  # [H_kv, D]

    k_q2 = quantize_k_time_grouped(k_slice, 2, group_size)
    k_q4 = quantize_k_time_grouped(k_slice, 4, group_size)

    mask_fp16 = torch.zeros((h_kv, d), dtype=torch.bool, device=k_slice.device)
    mask_int4 = torch.zeros((h_kv, d), dtype=torch.bool, device=k_slice.device)
    if c_fp16 > 0:
        mask_fp16.scatter_(-1, ranked[:, :c_fp16], True)
    if c_int4 > 0:
        mask_int4.scatter_(-1, ranked[:, c_fp16 : c_fp16 + c_int4], True)

    out = k_q2
    out = torch.where(mask_int4.view(1, h_kv, 1, d), k_q4, out)
    out = torch.where(mask_fp16.view(1, h_kv, 1, d), k_slice, out)
    return out


def quantize_k_with_outlier_token_detach(
    k_slice: torch.Tensor,
    scores: torch.Tensor | None,
    group_size: int = 32,
    tier_counts: tuple[int, int, int] = (4, 33, 91),
    n_detach_tokens: int = 2,
    uniform_bits: int | None = None,
) -> torch.Tensor:
    """Exp 3: Detach top-k secondary-sink / outlier tokens inside each 32-token group
    before computing min/max scale, keeping detached tokens in BF16.
    k_slice: [1, H_kv, T_page, D] where T_page % group_size == 0.
    """
    bsz, h_kv, t_page, d = k_slice.shape
    n_g = t_page // group_size
    grouped = k_slice.float().view(bsz, h_kv, n_g, group_size, d)
    # Token outlierness within its 32-token group: L_inf deviation from group median across channels
    med = grouped.median(dim=3, keepdim=True).values
    dev = (grouped - med).abs().amax(dim=-1)  # [B, H_kv, n_g, group_size]
    _, top_tok_idx = torch.topk(dev, k=min(n_detach_tokens, group_size), dim=-1)  # [B, H_kv, n_g, k]
    tok_mask = torch.zeros_like(dev, dtype=torch.bool)
    tok_mask.scatter_(-1, top_tok_idx, True)  # True = detached token

    # Replace detached tokens with group median temporarily so they do NOT inflate min/max scale!
    cleaned = torch.where(tok_mask.unsqueeze(-1), med.expand_as(grouped), grouped).to(k_slice.dtype)
    cleaned_flat = cleaned.view(bsz, h_kv, t_page, d)

    if uniform_bits is not None:
        quant_clean = quantize_k_time_grouped(cleaned_flat, uniform_bits, group_size)
    else:
        assert scores is not None
        quant_clean = quantize_k_hetero_channels(cleaned_flat, scores, group_size, tier_counts)

    # Restore detached outlier tokens in full BF16 precision
    full_tok_mask = tok_mask.view(bsz, h_kv, t_page, 1)
    return torch.where(full_tok_mask, k_slice, quant_clean)


def quantize_v_uniform(v_slice: torch.Tensor, n_bits: int, group_size: int = 32) -> torch.Tensor:
    """Standard per-token feature-grouped V quantization: [B, H_kv, T_page, D]."""
    if n_bits >= 16:
        return v_slice
    return fake_quant_last_dim(v_slice, n_bits, group_size)


def quantize_v_hetero_channels(
    v_slice: torch.Tensor,
    v_channel_scores: torch.Tensor,
    group_size: int = 32,
    tier_counts: tuple[int, int, int] = (4, 16, 108),
) -> torch.Tensor:
    """W_O-aware channel-heterogeneous V quantization!
    Crucially, gathering channels by sensitivity rank BEFORE grouping along D also prevents
    outlier V channels from polluting the scale of quiet V channels in the same per-token group!
    Default tier_counts (4 fp16, 16 int4, 108 int2) = (64 + 64 + 216)/128 = 2.6875 bits
    (or (2, 12, 114) = 2.406 bits; configurable to match exact bit budget).
    """
    bsz, h_kv, t_page, d = v_slice.shape
    c_fp16, c_int4, c_int2 = tier_counts
    ranked = torch.argsort(v_channel_scores, dim=-1, descending=True)  # [H_kv, D]
    idx_exp = ranked.view(1, h_kv, 1, d).expand(bsz, h_kv, t_page, d)
    v_sorted = torch.gather(v_slice, -1, idx_exp)

    parts = []
    if c_fp16 > 0:
        parts.append(v_sorted[..., :c_fp16])
    if c_int4 > 0:
        v4 = v_sorted[..., c_fp16 : c_fp16 + c_int4]
        parts.append(fake_quant_last_dim(v4, 4, min(group_size, c_int4)))
    if c_int2 > 0:
        v2 = v_sorted[..., c_fp16 + c_int4 :]
        parts.append(fake_quant_last_dim(v2, 2, min(group_size, c_int2)))

    v_quant_sorted = torch.cat(parts, dim=-1)
    out = torch.empty_like(v_slice)
    out.scatter_(-1, idx_exp, v_quant_sorted)
    return out


def quantize_v_hetero_tokens(
    v_slice: torch.Tensor,
    token_importance: torch.Tensor,
    group_size: int = 32,
    high_frac: float = 0.15,
    high_bits: int = 4,
    low_bits: int = 2,
) -> torch.Tensor:
    """Attention-received token-heterogeneous V quantization:
    Top `high_frac` heavily attended tokens in the page get INT4 (or BF16), rest INT2.
    For high_frac=0.20, high_bits=4, low_bits=2 -> avg V bits = 2.40 bits.
    token_importance: [H_kv, T_page]
    """
    bsz, h_kv, t_page, d = v_slice.shape
    k_top = max(1, int(round(t_page * high_frac)))
    _, top_idx = torch.topk(token_importance, k=k_top, dim=-1)  # [H_kv, k_top]
    t_mask = torch.zeros((h_kv, t_page), dtype=torch.bool, device=v_slice.device)
    t_mask.scatter_(-1, top_idx, True)

    v_low = fake_quant_last_dim(v_slice, low_bits, group_size)
    v_high = v_slice if high_bits >= 16 else fake_quant_last_dim(v_slice, high_bits, group_size)
    return torch.where(t_mask.view(1, h_kv, t_page, 1), v_high, v_low)
