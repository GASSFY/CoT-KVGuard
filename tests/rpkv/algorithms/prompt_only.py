"""Prompt-only Q-aware: Map is frozen at end of prefill. No 512-token decode wait."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .maps import build_k_level_map_rpkv, head_weight_rpkv, head_weight_sweet

SWEET_FLOOR_IDS = {"A0", "A1", "A1-delayed", "A1-delayed-prompt-range", "A2-floor"}
RPKV_SQRT_IDS = {"A2", "A3"}


def compute_prompt_q_stat(
    query: torch.Tensor,
    n_kv_heads: int,
    *,
    left_pad: int = 0,
    prompt_len: int | None = None,
) -> torch.Tensor:
    """ABS FIRST, then mean over GQA groups and (non-pad) tokens.

    Matches the official online path:
      abs().view(B, Hkv, G, T, D).mean(dim=2) over prompt tokens only.
    Returns ``[B, Hkv, D]``.
    """
    b, hq, t, d = query.shape
    if hq % n_kv_heads != 0:
        raise ValueError("Hq must be divisible by Hkv")
    g = hq // n_kv_heads
    if prompt_len is None:
        prompt_len = t - left_pad
    start = left_pad
    end = min(t, left_pad + prompt_len)
    if end <= start:
        raise ValueError("empty prompt span after padding")
    q = query[:, :, start:end, :]
    q = q.reshape(b, n_kv_heads, g, end - start, d)
    return q.abs().mean(dim=(2, 3))


def official_style_prompt_abs_q(
    abs_q_b_hkv_t_d: torch.Tensor,
    *,
    left_pad: int,
    prompt_len: int,
) -> torch.Tensor:
    """Replicate online_paged_quant aggregation on already GQA-reduced abs_q.

    ``abs_q_b_hkv_t_d`` is ``[B, Hkv, T, D]`` after ``mean(dim=G)``.
    Sums over ``[left_pad, left_pad+prompt_len)`` then divides by token count.
    """
    start = left_pad
    end = left_pad + prompt_len
    seg = abs_q_b_hkv_t_d[:, :, start:end, :]
    return seg.sum(dim=2) / float(max(prompt_len, 1))


def page_k_range(k_slice: torch.Tensor) -> torch.Tensor:
    """Original page-level K range: amax - amin over tokens. ``[H, D]`` for B=1."""
    return k_slice[0].float().amax(dim=1) - k_slice[0].float().amin(dim=1)


@dataclass
class PromptOnlyState:
    prompt_abs_q: torch.Tensor | None = None
    k_range_sum: torch.Tensor | None = None
    k_range_pages: int = 0
    cal_k_map: np.ndarray | None = None
    k_map_frozen: bool = False
    extra: dict = field(default_factory=dict)


def freeze_prompt_k_map(
    state: PromptOnlyState,
    *,
    head_weight: torch.Tensor,
    target_k_bits: float = 2.92,
    k_int8_frac: float = 0.02,
) -> np.ndarray:
    if state.prompt_abs_q is None or state.k_range_sum is None:
        raise ValueError("prompt Q and K range must be collected during prefill")
    kr = state.k_range_sum / float(max(state.k_range_pages, 1))
    k_map = build_k_level_map_rpkv(
        state.prompt_abs_q,
        kr,
        head_weight,
        target_k_bits=target_k_bits,
        k_int8_frac=k_int8_frac,
    )
    state.cal_k_map = k_map
    state.k_map_frozen = True
    return k_map


def collect_prompt_page(state: PromptOnlyState, abs_q_page: torch.Tensor, k_slice: torch.Tensor) -> None:
    """``abs_q_page`` is ``[L, Hkv, D]`` or ``[Hkv, D]`` already reduced over GQA+tokens."""
    kr = page_k_range(k_slice)
    if abs_q_page.ndim == 2:
        abs_q_page = abs_q_page.unsqueeze(0)
        kr = kr.unsqueeze(0)
    if state.prompt_abs_q is None:
        state.prompt_abs_q = torch.zeros_like(abs_q_page)
        state.k_range_sum = torch.zeros_like(abs_q_page)
    n = state.extra.get("prompt_q_pages", 0)
    state.prompt_abs_q = (state.prompt_abs_q * n + abs_q_page) / float(n + 1)
    state.extra["prompt_q_pages"] = n + 1
    assert state.k_range_sum is not None
    layer = abs_q_page.shape[0]
    if kr.shape[0] == 1 and layer > 1:
        state.k_range_sum[0] = state.k_range_sum[0] + kr[0].to(state.k_range_sum.device)
    else:
        state.k_range_sum = state.k_range_sum + kr.to(state.k_range_sum.device)
    state.k_range_pages += 1


def head_weight_for_experiment(exp_id: str, prior: torch.Tensor) -> torch.Tensor:
    if exp_id in SWEET_FLOOR_IDS:
        return head_weight_sweet(prior)
    if exp_id in RPKV_SQRT_IDS:
        return head_weight_rpkv(prior)
    raise ValueError(f"unknown experiment {exp_id}")


def sealed_page_count(prompt_len: int, sink: int = 32, page_size: int = 128) -> int:
    """Number of full pages after sink that are sealed once prompt is written."""
    return max(0, prompt_len - sink) // page_size


def unsealed_tail_tokens(prompt_len: int, sink: int = 32, page_size: int = 128) -> int:
    return max(0, prompt_len - sink) % page_size
