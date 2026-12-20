"""CoT-KVGuard Modular Hypothesis & Quantization Library.

Implements graded, plug-and-play causal components across K and V so we can
systematically measure BOTH effectiveness AND Compute-ROI:

  K-Head Allocation (`kh_mode`):
    - "equal"         (KH-0): Equal channel quota per head (0 runtime cost)
    - "offline_prior" (KH-1): Disjoint calibration prior of head long-range mass (0 runtime cost)
    - "online_tcal"   (KH-2): Single early-decode online head retrieval mass at T_cal (low cost)
    - "fusion"        (KH-3): 50/50 fusion of offline prior + online T_cal mass (low cost)

  K-Channel Calibration (`kc_mode`):
    - "prompt_fp16"       (KC-0a): Prompt-frozen |Q|*range(K) with FP16/INT4/INT2 tiers (MixKVQ style)
    - "prompt_int8"       (KC-0b): Prompt-frozen |Q|*range(K) with INT8/INT4/INT2 bit-reclaim
    - "tcal_forward"      (KC-1):  Single calibration at T_cal; early pages [0..p_cal-1] untouched
    - "tcal_refresh"      (KC-2):  Single calibration at T_cal + one-shot refresh of early pages
    - "periodic_1024"     (KC-3):  Re-calibrate K channel mask every 8 pages (1024 tokens)

  V-Side Protection (`vp_mode`):
    - "homog_int2"        (VP-0): Homogeneous INT2 V (2.00b baseline)
    - "wo_channel"        (VP-1): Static W_O column-norm channel tiering only (0 dynamic state)
    - "write_payload"     (VP-2): W_O channel + write-time 32-group ||V * w_o||_2 payload (tiny cost)
    - "write_payload_tok" (VP-2t): Unstructured per-token payload variant (tests alignment penalty)
    - "reswin_hit"        (VP-3): W_O channel + residual-window causal attention hits before seal
    - "staging_1k_iso"    (VP-4a): 1024-tok INT4 staging buffer + delayed demotion (iso-bit)
    - "staging_1k_ceil"   (VP-4b): 1024-tok INT4 staging buffer + full M-tile history (ceiling check)
    - "oracle_fut_hit"    (VP-Ora): Theoretical upper bound using full-trajectory future attention
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from cot_kvguard.bit_budget import (
    KVBudgetReport,
    build_budget_report,
    meta_bits_per_elem,
    summarize_k_level_map,
    summarize_v_arbitrary_scheme,
    summarize_v_tile32_scheme,
)
from cot_kvguard.quant_ops import (
    allocate_tier_counts,
    fake_quant_last_dim,
    quantize_k_hetero_channels,
    quantize_k_time_grouped,
    quantize_v_hetero_channels,
    quantize_v_uniform,
)


@dataclass
class CoTKVGuardConfig:
    name: str
    budget_tier: str                 # "iso_248" or "sweet_271"
    kh_mode: str = "offline_prior"   # "equal" | "offline_prior" | "online_tcal" | "fusion"
    kc_mode: str = "tcal_refresh"    # "prompt_fp16" | "prompt_int8" | "tcal_forward" | "tcal_refresh" | "periodic_1024"
    vp_mode: str = "write_payload"   # "homog_int2" | "wo_channel" | "write_payload" | "write_payload_tok" | "reswin_hit" | "staging_1k_iso" | "staging_1k_ceil" | "oracle_fut_hit"
    t_cal: int = 512                 # 256, 512, or 1024 decode tokens
    k_target_bits: float = 2.92      # target nominal data bits for K
    v_int4_tiles: int = 4            # out of 16 [32x32] tiles per 128x128 page -> 2.0 + 0.125 * v_int4_tiles bits
    k_int8_frac: float = 0.02        # top 2% channels globally get INT8 (when using INT8/4/2)
    normalize_channels: bool | float = True
    staging_pages: int = 8           # 8 pages = 1024 tokens for VP-4 staging buffer
    group_size: int = 32
    compute_cost_tier: int = 1       # 0=zero-online, 1=tiny-1shot, 2=per-step-light, 3=staging-repack, 4=oracle


def precompute_wo_sorted_blocks(wo_norms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline precomputation from model's static W_O column norms `[L, H_kv, D]`:
    Returns:
      - `wo_perm`:    `[L, H_kv, D]` channel indices sorted descending by ||W_O[:, c]||_2
      - `wo_invperm`: `[L, H_kv, D]` inverse permutation to scatter back
      - `wo_block_w`: `[L, H_kv, 4]` mean W_O norm of each 32-channel block C0..C3
    """
    n_l, n_h, d = wo_norms.shape
    assert d == 128, f"Expected head_dim=128, got {d}"
    wo_perm = torch.argsort(wo_norms, dim=-1, descending=True)
    wo_invperm = torch.argsort(wo_perm, dim=-1)
    sorted_wo = torch.gather(wo_norms, -1, wo_perm)
    wo_block_w = sorted_wo.view(n_l, n_h, 4, 32).mean(dim=-1)
    # Normalize block weights per head so mean = 1.0
    wo_block_w = wo_block_w / (wo_block_w.mean(dim=-1, keepdim=True) + 1e-8)
    return wo_perm, wo_invperm, wo_block_w


def build_k_level_map(
    q_abs: torch.Tensor,                    # [L, H_kv, D]
    k_range: torch.Tensor,                  # [L, H_kv, D]
    *,
    kh_mode: str,
    target_k_bits: float,
    use_fp16_top_tier: bool = False,
    k_int8_frac: float = 0.02,
    offline_head_prior: torch.Tensor | None = None,  # [L, H_kv]
    online_head_mass: torch.Tensor | None = None,    # [L, H_kv]
    normalize_channels: bool | float = True,
) -> np.ndarray:
    """Construct `[L, H_kv, D]` integer level map:
    0 -> INT2, 1 -> INT4, 2 -> INT8, 3 -> BF16.
    """
    n_l, n_h, d = q_abs.shape
    ch_sens = (q_abs.float() * k_range.float()).cpu()

    if use_fp16_top_tier and kh_mode == "equal":
        # Exact MixKVQ per-head tier allocation (e.g. 4 FP16, 33 INT4, 91 INT2 for 2.953b)
        c_fp16 = 4 if target_k_bits >= 2.85 else 2
        rem_bits = target_k_bits * d - c_fp16 * 16 - (d - c_fp16) * 2
        c_int4 = max(0, min(d - c_fp16, int(round(rem_bits / 2.0))))
        levels = np.zeros((n_l, n_h, d), dtype=np.int64)
        order = torch.argsort(ch_sens, dim=-1, descending=True).numpy()
        for l_i in range(n_l):
            for h_i in range(n_h):
                idx = order[l_i, h_i]
                levels[l_i, h_i, idx[:c_fp16]] = 3
                levels[l_i, h_i, idx[c_fp16 : c_fp16 + c_int4]] = 1
        return levels

    if kh_mode == "equal":
        # Equal per-head INT8/INT4/INT2 quota
        c_int8 = max(1, int(round(d * k_int8_frac)))
        rem_extra = (target_k_bits - 2.0) * d - c_int8 * 6.0
        c_int4 = max(0, min(d - c_int8, int(round(rem_extra / 2.0))))
        levels = np.zeros((n_l, n_h, d), dtype=np.int64)
        order = torch.argsort(ch_sens, dim=-1, descending=True).numpy()
        for l_i in range(n_l):
            for h_i in range(n_h):
                idx = order[l_i, h_i]
                levels[l_i, h_i, idx[:c_int8]] = 2
                levels[l_i, h_i, idx[c_int8 : c_int8 + c_int4]] = 1
        return levels

    # Global cross-(layer, head) allocation weighted by head retrieval importance
    if kh_mode == "offline_prior":
        assert offline_head_prior is not None
        hm = offline_head_prior.float().cpu()
    elif kh_mode == "online_tcal":
        assert online_head_mass is not None
        hm = online_head_mass.float().cpu()
    elif kh_mode == "fusion":
        assert offline_head_prior is not None and online_head_mass is not None
        p_norm = offline_head_prior.float().cpu()
        p_norm = p_norm / (p_norm.mean() + 1e-8)
        o_norm = online_head_mass.float().cpu()
        o_norm = o_norm / (o_norm.mean() + 1e-8)
        hm = 0.5 * p_norm + 0.5 * o_norm
    else:
        raise ValueError(f"Unknown kh_mode: {kh_mode}")

    hm_norm = hm / (hm.mean() + 1e-8)
    # Smooth floor (0.30) preserves extreme RoPE outlier channels even on local induction heads
    head_weight = (0.30 + 0.70 * hm_norm.clamp(min=0.0).sqrt()).unsqueeze(-1)  # [L, H_kv, 1]
    scale = ch_sens.mean(dim=-1, keepdim=True) + 1e-8
    if normalize_channels == 0.5:
        scale = scale.sqrt()
    elif normalize_channels not in (False, True):
        raise ValueError("Expected normalization exponent 0, 0.5 or 1")
    ch_norm = ch_sens / scale
    global_score = (head_weight * (ch_norm if normalize_channels else ch_sens)).reshape(-1).numpy()

    total_c = n_l * n_h * d
    if use_fp16_top_tier:
        n_fp16 = int(round(total_c * (4.0 / 128.0 if target_k_bits >= 2.85 else 2.0 / 128.0)))
        rem_extra = (target_k_bits - 2.0) * total_c - n_fp16 * 14.0
        n_int4 = max(0, min(total_c - n_fp16, int(round(rem_extra / 2.0))))
        order = np.argsort(-global_score)
        levels = np.zeros(total_c, dtype=np.int64)
        levels[order[:n_fp16]] = 3
        levels[order[n_fp16 : n_fp16 + n_int4]] = 1
        return levels.reshape(n_l, n_h, d)

    n_int8 = int(round(total_c * k_int8_frac))
    rem_extra = (target_k_bits - 2.0) * total_c - n_int8 * 6.0
    n_int4 = max(0, min(total_c - n_int8, int(round(rem_extra / 2.0))))
    order = np.argsort(-global_score)
    levels = np.zeros(total_c, dtype=np.int64)
    levels[order[:n_int8]] = 2
    levels[order[n_int8 : n_int8 + n_int4]] = 1
    return levels.reshape(n_l, n_h, d)


_LVL_GPU_CACHE: dict[tuple[bytes, str], tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}


def quantize_k_by_level_map(
    k_slice: torch.Tensor,  # [B, H_kv, T_page, D]
    lvl_hd: np.ndarray,
    group_size: int = 32,
) -> torch.Tensor:
    """Zero-sync vectorized time-grouped K fake-quantization for codes {0:INT2, 1:INT4, 2:INT8, 3:BF16}."""
    from .kernels.runtime import enabled
    if enabled() and k_slice.is_cuda and group_size == 32 and k_slice.shape[-2] % 32 == 0 and k_slice.shape[-1] % 32 == 0:
        from .kernels.fused_quant import key_by_level
        return key_by_level(k_slice, lvl_hd)
    key = (lvl_hd.tobytes(), str(k_slice.device))
    cached = _LVL_GPU_CACHE.get(key)
    if cached is None:
        dev = k_slice.device
        h_kv, d = lvl_hd.shape
        m1 = torch.from_numpy(lvl_hd == 1).to(dev).view(1, h_kv, 1, d) if (lvl_hd == 1).any() else None
        m2 = torch.from_numpy(lvl_hd == 2).to(dev).view(1, h_kv, 1, d) if (lvl_hd == 2).any() else None
        m3 = torch.from_numpy(lvl_hd == 3).to(dev).view(1, h_kv, 1, d) if (lvl_hd == 3).any() else None
        if len(_LVL_GPU_CACHE) > 4096:
            _LVL_GPU_CACHE.clear()
        _LVL_GPU_CACHE[key] = (m1, m2, m3)
        cached = (m1, m2, m3)

    m1, m2, m3 = cached
    out = quantize_k_time_grouped(k_slice, 2, group_size)
    if m1 is not None:
        out = torch.where(m1, quantize_k_time_grouped(k_slice, 4, group_size), out)
    if m2 is not None:
        out = torch.where(m2, quantize_k_time_grouped(k_slice, 8, group_size), out)
    if m3 is not None:
        out = torch.where(m3, k_slice, out)
    return out


_WO_GPU_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}


def quantize_v_tile32(
    v_slice: torch.Tensor,          # [1, H_kv, 128, 128]
    wo_norms_l: torch.Tensor,       # [H_kv, 128]
    wo_perm_l: torch.Tensor,        # [H_kv, 128]
    wo_invperm_l: torch.Tensor,     # [H_kv, 128]
    wo_block_w_l: torch.Tensor,     # [H_kv, 4]
    *,
    vp_mode: str,
    n_int4_tiles: int,
    group_attn_hits: torch.Tensor | None = None,  # [H_kv, 4] causal or oracle group attention hits
    group_size: int = 32,
) -> torch.Tensor:
    """Hardware-aligned [4 token-groups x 4 W_O channel-blocks = 16 tiles] V quantizer.
    Guarantees 100% 32-element group alignment (1.0 meta bit/elem, zero bitmask bloat)
    and exact `2.0 + 0.125 * n_int4_tiles` data bits on every sealed page!
    """
    if vp_mode == "homog_int2" or n_int4_tiles <= 0:
        return quantize_v_uniform(v_slice, 2, group_size)

    bsz, h_kv, t_p, d = v_slice.shape
    assert bsz == 1 and t_p == 128 and d == 128, f"Expected [1, H, 128, 128], got {v_slice.shape}"
    device = v_slice.device

    wkey = (int(wo_norms_l.data_ptr()), int(wo_perm_l.data_ptr()), device.index or 0)
    wcached = _WO_GPU_CACHE.get(wkey)
    if wcached is None:
        idx_exp = wo_perm_l.to(device).view(1, h_kv, 1, d).expand(1, h_kv, t_p, d).contiguous()
        inv_exp = wo_invperm_l.to(device).view(1, h_kv, 1, d).expand(1, h_kv, t_p, d).contiguous()
        wb = wo_block_w_l.to(device).unsqueeze(1).contiguous()
        wo_vec = wo_norms_l.to(device).contiguous()
        if len(_WO_GPU_CACHE) > 512:
            _WO_GPU_CACHE.clear()
        # Keep source storage alive so later models cannot reuse cached pointer keys.
        _WO_GPU_CACHE[wkey] = (idx_exp, inv_exp, wb, wo_vec, wo_norms_l, wo_perm_l)
        wcached = _WO_GPU_CACHE[wkey]
    idx_exp, inv_exp, wb, wo_vec = wcached[:4]
    v_sorted = torch.gather(v_slice, -1, idx_exp)  # [1, H_kv, 128, 128]

    if n_int4_tiles >= 16:
        q4_sorted = fake_quant_last_dim(v_sorted, 4, 32)
        return torch.gather(q4_sorted, -1, inv_exp)

    # Quantize all 16 tiles at INT2 and INT4 along the 32-channel block axis (exact 32-group!)
    tiles = v_sorted.view(h_kv, 4, 32, 4, 32)  # [H_kv, G_tok=4, 32, B_ch=4, 32]
    from .kernels.runtime import enabled
    fused_selection = enabled() and v_slice.is_cuda and vp_mode != "wo_channel" and v_slice.stride(-1) == 1
    if not fused_selection:
        q2_tiles = fake_quant_last_dim(tiles, 2, 32)
        q4_tiles = fake_quant_last_dim(tiles, 4, 32)

    if vp_mode == "wo_channel":
        # Pure static W_O channel allocation without token-group differentiation!
        if n_int4_tiles % 4 == 0:
            n_ch_blocks = n_int4_tiles // 4
            tile_mask = torch.zeros((h_kv, 4, 4), dtype=torch.bool, device=device)
            tile_mask[:, :, :n_ch_blocks] = True
            out_tiles = torch.where(tile_mask.view(h_kv, 4, 1, 4, 1), q4_tiles, q2_tiles)
            out_sorted = out_tiles.view(1, h_kv, t_p, d)
            return torch.gather(out_sorted, -1, inv_exp)
        else:
            # e.g. n_int4_tiles=3 -> 2.375b -> exact top 24 W_O-sorted channels get INT4 across all tokens
            c4 = n_int4_tiles * 8  # 3 * 8 = 24 channels -> (24*4 + 104*2)/128 = 2.375b
            v_q4_all = q4_tiles.view(1, h_kv, t_p, d)
            v_q2_all = q2_tiles.view(1, h_kv, t_p, d)
            ch_mask = torch.arange(d, device=device).view(1, 1, 1, d) < c4
            out_sorted = torch.where(ch_mask, v_q4_all, v_q2_all)
            return torch.gather(out_sorted, -1, inv_exp)

    # Compute per-tile [H_kv, G_tok=4, B_ch=4] sensitivity score
    # Channel-block spread on each token-group: RMS quantization sensitivity
    t_float = tiles.float()
    tile_range = t_float.amax(dim=(2, 4)) - t_float.amin(dim=(2, 4))  # [H_kv, 4, 4]

    tok_payload = (v_slice[0].float() * wo_vec.unsqueeze(1)).norm(dim=-1)  # [H_kv, 128]
    grp_payload = tok_payload.view(h_kv, 4, 32).square().mean(dim=-1).sqrt()  # [H_kv, 4]
    grp_payload = grp_payload / (grp_payload.mean(dim=-1, keepdim=True) + 1e-8)

    if vp_mode == "write_payload" or group_attn_hits is None:
        tau_g = grp_payload  # [H_kv, 4]
    elif vp_mode in ("reswin_hit", "staging_1k_iso", "staging_1k_ceil", "oracle_fut_hit"):
        hits = group_attn_hits.to(device).float()  # [H_kv, 4]
        hits_norm = hits / (hits.mean(dim=-1, keepdim=True) + 1e-8)
        # Fuse observed attention hit heat with write-time projected Value norm
        tau_g = (0.35 + 0.65 * hits_norm.clamp(min=0.0).sqrt()) * grp_payload
    else:
        raise ValueError(f"Unsupported tile32 vp_mode: {vp_mode}")

    tile_score = tau_g.unsqueeze(-1) * wb * (0.25 + 0.75 * tile_range / (tile_range.mean(dim=(1, 2), keepdim=True) + 1e-8))
    flat_score = tile_score.view(h_kv, 16)
    _, top_idx = torch.topk(flat_score, k=n_int4_tiles, dim=-1)
    flat_mask = torch.zeros((h_kv, 16), dtype=torch.bool, device=device).scatter_(-1, top_idx, True)
    from .integer_cache import capture_v
    capture = capture_v.get()
    if capture is not None:
        capture.append((v_sorted, flat_mask))
    if fused_selection:
        from .kernels.fused_quant import value_selected
        return value_selected(v_slice, idx_exp[0, :, 0, :].contiguous(), flat_mask)
    tile_mask = flat_mask.view(h_kv, 4, 1, 4, 1)

    out_tiles = torch.where(tile_mask, q4_tiles, q2_tiles)
    out_sorted = out_tiles.view(1, h_kv, t_p, d)
    return torch.gather(out_sorted, -1, inv_exp)


def quantize_v_unstructured_token_payload(
    v_slice: torch.Tensor,
    wo_norms_l: torch.Tensor,
    target_v_bits: float,
    group_size: int = 32,
) -> torch.Tensor:
    """VP-2t: Unstructured per-token + non-32-aligned channel variant (from preliminary exploration)
    matched to the exact same nominal `target_v_bits` (e.g. 2.375b or 2.500b) to test whether
    32x32 hardware tile alignment sacrifices any accuracy!
    """
    bsz, h_kv, t_p, d = v_slice.shape
    wo = wo_norms_l.to(v_slice.device)
    c4_base = 6
    base_bits = (c4_base * 4.0 + (d - c4_base) * 2.0) / d  # 2.09375b
    high_frac = max(0.02, min(0.50, (target_v_bits - base_bits) / (4.0 - base_bits)))

    v_ch_score = wo * (v_slice[0].float().amax(dim=1) - v_slice[0].float().amin(dim=1))
    v_base = quantize_v_hetero_channels(v_slice, v_ch_score, group_size=group_size, tier_counts=(0, c4_base, d - c4_base))
    tok_payload = (v_slice[0].float() * wo.unsqueeze(1)).norm(dim=-1)
    k_top = max(1, int(round(t_p * high_frac)))
    _, top_idx = torch.topk(tok_payload, k=k_top, dim=-1)
    t_mask = torch.zeros((h_kv, t_p), dtype=torch.bool, device=v_slice.device).scatter_(-1, top_idx, True)
    v_int4 = quantize_v_uniform(v_slice, 4, group_size)
    return torch.where(t_mask.view(1, h_kv, t_p, 1), v_int4, v_base)


def compute_config_budget(
    cfg: CoTKVGuardConfig,
    sample_k_levels: np.ndarray,
    *,
    avg_total_pages: int = 80,
) -> KVBudgetReport:
    """Compute exact nominal data bits & effective bits (with group metadata) for a `CoTKVGuardConfig`."""
    k_data, k_eff = summarize_k_level_map(sample_k_levels, group_size=cfg.group_size)

    if cfg.vp_mode == "homog_int2":
        v_data, v_eff = 2.0, 2.0 + meta_bits_per_elem(2, cfg.group_size)
    elif cfg.vp_mode == "write_payload_tok":
        target_v = 2.0 + 0.125 * cfg.v_int4_tiles
        base_bits = (6 * 4.0 + 122 * 2.0) / 128.0
        hf = max(0.02, min(0.50, (target_v - base_bits) / (4.0 - base_bits)))
        v_data, v_eff = summarize_v_arbitrary_scheme(hf, 4, (0, 6, 122), cfg.group_size)
    elif cfg.vp_mode == "staging_1k_iso":
        # Recent `staging_pages` (8 pages = 1024 tok) are full INT4 (16 tiles);
        # older pages use `max(0, v_int4_tiles - 2)` tiles so sequence-average <= target!
        st_frac = min(1.0, float(cfg.staging_pages) / float(max(avg_total_pages, 1)))
        hist_tiles = max(0, cfg.v_int4_tiles - 2)
        vd_hist, ve_hist = summarize_v_tile32_scheme(hist_tiles, cfg.group_size)
        vd_st, ve_st = summarize_v_tile32_scheme(16, cfg.group_size)
        v_data = st_frac * vd_st + (1.0 - st_frac) * vd_hist
        v_eff = st_frac * ve_st + (1.0 - st_frac) * ve_hist
    elif cfg.vp_mode == "staging_1k_ceil":
        st_frac = min(1.0, float(cfg.staging_pages) / float(max(avg_total_pages, 1)))
        vd_hist, ve_hist = summarize_v_tile32_scheme(cfg.v_int4_tiles, cfg.group_size)
        vd_st, ve_st = summarize_v_tile32_scheme(16, cfg.group_size)
        v_data = st_frac * vd_st + (1.0 - st_frac) * vd_hist
        v_eff = st_frac * ve_st + (1.0 - st_frac) * ve_hist
    else:
        v_data, v_eff = summarize_v_tile32_scheme(cfg.v_int4_tiles, cfg.group_size)

    return build_budget_report(
        cfg.name,
        k_data,
        k_eff,
        v_data,
        v_eff,
        extra_table_bytes_32k=32 * 8 * 128,
    )


def make_probe_policy_fns(
    cfg: CoTKVGuardConfig,
    wo_norms: torch.Tensor,
    offline_head_prior: torch.Tensor | None = None,
    frozen_maps: dict[str, dict] | None = None,
):
    """Build `(page_quant_fn, post_page_hook, sample_map_builder)` for `src.probe_runner.evaluate_page_policy`.

    If `frozen_maps` is provided as `{trace_id: {p_cal, prompt_map, cal_map, periodic_maps}}`,
    maps are injected and never rebuilt from oracle Q stats (case-study fairness).
    """
    from cot_kvguard.probe_runner import get_cache_kv

    wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)
    state: dict[str, dict] = {}

    def _get_trace_maps(ref_pack: dict) -> dict:
        tid = ref_pack["trace_id"]
        if tid in state:
            return state[tid]
        if frozen_maps is not None and tid in frozen_maps:
            info = frozen_maps[tid]
            state[tid] = info
            return info
        ora = ref_pack["oracle"]
        n_pages = max(1, ref_pack["n_full_pages"])
        sink = ref_pack["sink"]
        p_sz = ref_pack["page_size"]

        raw_p_cal = max(0, (max(0, ref_pack["prompt_len"] - sink) + cfg.t_cal) // p_sz - 1)
        p_cal = min(n_pages - 1, raw_p_cal)

        if cfg.t_cal <= 300:
            q_cal = ora["early256_abs_q"]
            h_online = ora["online_tcal512_head_lr"]
        elif cfg.t_cal <= 700:
            q_cal = ora["early512_abs_q"]
            h_online = ora["online_tcal512_head_lr"]
        else:
            q_cal = ora["early1024_abs_q"]
            h_online = ora["online_tcal1024_head_lr"]

        use_fp16 = (cfg.kc_mode == "prompt_fp16")
        init_kh = "equal" if cfg.kh_mode == "online_tcal" else (
            "offline_prior" if cfg.kh_mode == "fusion" else cfg.kh_mode
        )
        prompt_map = build_k_level_map(
            ora["prompt_abs_q"],
            ora["page_k_range"][:, 0],
            kh_mode=init_kh,
            target_k_bits=cfg.k_target_bits,
            use_fp16_top_tier=use_fp16,
            k_int8_frac=cfg.k_int8_frac, normalize_channels=cfg.normalize_channels,
            offline_head_prior=offline_head_prior,
            online_head_mass=h_online,
        )
        cal_k_range = ora["page_k_range"][:, : p_cal + 1].mean(dim=1)
        cal_map = build_k_level_map(
            q_cal,
            cal_k_range,
            kh_mode=cfg.kh_mode,
            target_k_bits=cfg.k_target_bits,
            use_fp16_top_tier=use_fp16,
            k_int8_frac=cfg.k_int8_frac, normalize_channels=cfg.normalize_channels,
            offline_head_prior=offline_head_prior,
            online_head_mass=h_online,
        )
        periodic_maps = {}
        if cfg.kc_mode == "periodic_1024":
            for p_i in range(0, n_pages, 8):
                q_p = ora["prefix_page_abs_q"][:, p_i]
                kr_p = ora["page_k_range"][:, : p_i + 1].mean(dim=1)
                kh_p = init_kh if p_i < p_cal else cfg.kh_mode
                periodic_maps[p_i] = build_k_level_map(
                    q_p,
                    kr_p,
                    kh_mode=kh_p,
                    target_k_bits=cfg.k_target_bits,
                    use_fp16_top_tier=False,
                    k_int8_frac=cfg.k_int8_frac, normalize_channels=cfg.normalize_channels,
                    offline_head_prior=offline_head_prior,
                    online_head_mass=h_online,
                )

        info = {
            "p_cal": p_cal,
            "prompt_map": prompt_map,
            "cal_map": cal_map,
            "periodic_maps": periodic_maps,
        }
        state[tid] = info
        return info

    def _quant_v_single_page(l_idx: int, p_idx: int, v_slice: torch.Tensor, ref_pack: dict) -> torch.Tensor:
        ora = ref_pack["oracle"]
        if cfg.vp_mode == "homog_int2":
            return quantize_v_uniform(v_slice, 2, cfg.group_size)
        if cfg.vp_mode == "write_payload_tok":
            target_v = 2.0 + 0.125 * cfg.v_int4_tiles
            return quantize_v_unstructured_token_payload(v_slice, wo_norms[l_idx], target_v, cfg.group_size)
        if cfg.vp_mode in ("staging_1k_iso", "staging_1k_ceil"):
            # Seal into INT4 staging buffer first; demotion happens at p_idx + staging_pages!
            return quantize_v_tile32(
                v_slice,
                wo_norms[l_idx],
                wo_perm[l_idx],
                wo_invperm[l_idx],
                wo_block_w[l_idx],
                vp_mode="wo_channel",
                n_int4_tiles=16,
                group_size=cfg.group_size,
            )

        hits = None
        if cfg.vp_mode == "reswin_hit":
            hits = ora["reswin_group_attn"][l_idx, p_idx]
        elif cfg.vp_mode == "oracle_fut_hit":
            h_kv = wo_norms.shape[1]
            hits = ora["token_future_attn"][l_idx, p_idx].view(h_kv, 4, 32).sum(dim=-1)

        return quantize_v_tile32(
            v_slice,
            wo_norms[l_idx],
            wo_perm[l_idx],
            wo_invperm[l_idx],
            wo_block_w[l_idx],
            vp_mode=cfg.vp_mode,
            n_int4_tiles=cfg.v_int4_tiles,
            group_attn_hits=hits,
            group_size=cfg.group_size,
        )

    def page_quant_fn(l_idx: int, p_idx: int, k_slice: torch.Tensor, v_slice: torch.Tensor, ref_pack: dict):
        info = _get_trace_maps(ref_pack)
        p_cal = info["p_cal"]

        if cfg.kc_mode in ("prompt_fp16", "prompt_int8"):
            k_hat = quantize_k_by_level_map(k_slice, info["prompt_map"][l_idx], cfg.group_size)
        elif cfg.kc_mode == "tcal_forward":
            lvl = info["prompt_map"][l_idx] if p_idx < p_cal else info["cal_map"][l_idx]
            k_hat = quantize_k_by_level_map(k_slice, lvl, cfg.group_size)
        elif cfg.kc_mode == "tcal_refresh":
            if p_idx < p_cal:
                # Hold tiny early-page K in buffer until single calibration fires at p_cal
                k_hat = k_slice
            else:
                k_hat = quantize_k_by_level_map(k_slice, info["cal_map"][l_idx], cfg.group_size)
        elif cfg.kc_mode == "periodic_1024":
            anchor = (p_idx // 8) * 8
            k_hat = quantize_k_by_level_map(k_slice, info["periodic_maps"][anchor][l_idx], cfg.group_size)
        else:
            raise ValueError(f"Unknown kc_mode: {cfg.kc_mode}")

        v_hat = _quant_v_single_page(l_idx, p_idx, v_slice, ref_pack)
        return k_hat, v_hat

    def post_page_hook(cache, completed_p_idx: int, sink: int, page_size: int, ref_pack: dict) -> None:
        info = _get_trace_maps(ref_pack)
        p_cal = info["p_cal"]
        n_layers = wo_norms.shape[0]
        ora = ref_pack["oracle"]

        # 1. One-shot early-page K refresh at p_cal (for KC-2: tcal_refresh)
        if cfg.kc_mode == "tcal_refresh" and completed_p_idx == p_cal and p_cal > 0:
            for prev_p in range(p_cal):
                ps = sink + prev_p * page_size
                pe = ps + page_size
                for l_idx in range(n_layers):
                    k_cache, _ = get_cache_kv(cache, l_idx)
                    k_cache[:, :, ps:pe, :] = quantize_k_by_level_map(
                        k_cache[:, :, ps:pe, :], info["cal_map"][l_idx], cfg.group_size
                    )

        # 2. Delayed INT4 -> INT2 demotion when page exits 1024-tok staging buffer (for VP-4)
        if cfg.vp_mode in ("staging_1k_iso", "staging_1k_ceil"):
            demote_p = completed_p_idx - cfg.staging_pages
            if demote_p >= 0:
                ds = sink + demote_p * page_size
                de = ds + page_size
                hist_tiles = max(0, cfg.v_int4_tiles - 2) if cfg.vp_mode == "staging_1k_iso" else cfg.v_int4_tiles
                for l_idx in range(n_layers):
                    _, v_cache = get_cache_kv(cache, l_idx)
                    v_staged = v_cache[:, :, ds:de, :]
                    hits = ora["stage1k_group_attn"][l_idx, demote_p]
                    v_cache[:, :, ds:de, :] = quantize_v_tile32(
                        v_staged,
                        wo_norms[l_idx],
                        wo_perm[l_idx],
                        wo_invperm[l_idx],
                        wo_block_w[l_idx],
                        vp_mode="staging_1k_iso",
                        n_int4_tiles=hist_tiles,
                        group_attn_hits=hits,
                        group_size=cfg.group_size,
                    )

    def get_sample_map(ref_pack: dict) -> np.ndarray:
        return _get_trace_maps(ref_pack)["cal_map"]

    return page_quant_fn, post_page_hook, get_sample_map


@torch.inference_mode()
def calibrate_disjoint_head_prior(
    model,
    tokenizer,
    calib_traces: list[dict],
    *,
    sink: int = 32,
    max_cal_len: int = 8192,
) -> torch.Tensor:
    """Compute intrinsic Long-Range Retrieval Head prior `[L, H_kv]` on strictly disjoint
    calibration traces (e.g. 2 s1K-1.1 traces excluded from all evaluation sets).
    """
    from cot_kvguard.probe_runner import _rotary_fn_for_model

    device = next(model.parameters()).device
    n_l = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_g = n_q // n_kv
    d = model.config.hidden_size // n_q
    scale = float(d ** -0.5)
    apply_rotary = _rotary_fn_for_model(model)

    acc_prior = torch.zeros((n_l, n_kv), dtype=torch.float32)
    valid_cnt = 0

    for row in calib_traces:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        p_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
        r_ids = tokenizer(row["response"], add_special_tokens=False, return_tensors="pt").input_ids
        ids = torch.cat([p_ids, r_ids], dim=1)[:, :max_cal_len].to(device)
        if ids.shape[1] < 2048:
            continue

        cur_mass = torch.zeros((n_l, n_kv), dtype=torch.float32)
        hooks = []

        def mk_hook(l_idx: int):
            def h_fn(module, args, kwargs, output):
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                pos_emb = kwargs.get("position_embeddings", None)
                if hidden is None or pos_emb is None:
                    return
                t_len = hidden.shape[1]
                q = module.q_proj(hidden).view(1, t_len, n_q, d).transpose(1, 2)
                k = module.k_proj(hidden).view(1, t_len, n_kv, d).transpose(1, 2)
                cos, sin = pos_emb
                q, k = apply_rotary(q, k, cos, sin)
                q_pos = torch.arange(1280, t_len, 16, device=device)
                q_sub = q[0, :, q_pos, :].float()
                k_rep = k[0].repeat_interleave(n_g, dim=0).float()
                sc = torch.matmul(q_sub, k_rep.transpose(-1, -2)) * scale
                kp = torch.arange(t_len, device=device).view(1, 1, t_len)
                qp = q_pos.view(1, -1, 1)
                sc.masked_fill_(kp > qp, float("-inf"))
                pr = torch.softmax(sc, dim=-1)
                lr_mask = (kp >= sink) & ((qp - kp) >= 1024)
                mass = (pr * lr_mask).sum(dim=-1).mean(dim=-1).view(n_kv, n_g).mean(dim=1)
                cur_mass[l_idx] = mass.cpu()
            return h_fn

        for l_i, layer in enumerate(model.model.layers):
            hooks.append(layer.self_attn.register_forward_hook(mk_hook(l_i), with_kwargs=True))
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
        for h in hooks:
            h.remove()
        acc_prior += cur_mass
        valid_cnt += 1
        torch.cuda.empty_cache()

    return acc_prior / float(max(valid_cnt, 1))


def make_online_policy_fns(
    cfg: CoTKVGuardConfig,
    wo_norms: torch.Tensor,
    offline_head_prior: torch.Tensor | None = None,
    *,
    use_decode_q: bool = True,
):
    """Build `(quant_page_fn, post_page_fn, rollout_flags)` for `src.online_paged_quant.run_batched_paged_rollout`."""
    wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)
    n_layers = int(wo_norms.shape[0])
    use_fp16 = (cfg.kc_mode == "prompt_fp16")
    init_kh = "equal" if cfg.kh_mode == "online_tcal" else (
        "offline_prior" if cfg.kh_mode == "fusion" else cfg.kh_mode
    )

    def _p_cal_for(st, sink: int = 32, page_size: int = 128) -> int:
        return max(0, (max(0, st.prompt_len - sink) + cfg.t_cal) // page_size - 1)

    def _ensure_prompt_map(st) -> np.ndarray:
        if "prompt_k_map" not in st.extra:
            st.extra["prompt_k_map"] = build_k_level_map(
                st.prompt_abs_q,
                st.extra["init_k_range"],
                kh_mode=init_kh,
                target_k_bits=cfg.k_target_bits,
                use_fp16_top_tier=use_fp16,
                k_int8_frac=cfg.k_int8_frac, normalize_channels=cfg.normalize_channels,
                offline_head_prior=offline_head_prior,
                online_head_mass=None,
            )
        return st.extra["prompt_k_map"]

    def _quant_v_online(l_idx: int, p_idx: int, v_slice: torch.Tensor, st) -> torch.Tensor:
        if cfg.vp_mode == "homog_int2":
            return quantize_v_uniform(v_slice, 2, cfg.group_size)
        if cfg.vp_mode == "write_payload_tok":
            target_v = 2.0 + 0.125 * cfg.v_int4_tiles
            return quantize_v_unstructured_token_payload(v_slice, wo_norms[l_idx], target_v, cfg.group_size)
        if cfg.vp_mode in ("staging_1k_iso", "staging_1k_ceil"):
            return quantize_v_tile32(
                v_slice,
                wo_norms[l_idx],
                wo_perm[l_idx],
                wo_invperm[l_idx],
                wo_block_w[l_idx],
                vp_mode="wo_channel",
                n_int4_tiles=16,
                group_size=cfg.group_size,
            )
        hits = None
        if cfg.vp_mode == "reswin_hit":
            hits_dict = st.extra.get("tok_attn_hits", {})
            if p_idx in hits_dict:
                hits = hits_dict[p_idx][l_idx]
        return quantize_v_tile32(
            v_slice,
            wo_norms[l_idx],
            wo_perm[l_idx],
            wo_invperm[l_idx],
            wo_block_w[l_idx],
            vp_mode=cfg.vp_mode,
            n_int4_tiles=cfg.v_int4_tiles,
            group_attn_hits=hits,
            group_size=cfg.group_size,
        )

    def quant_page_fn(l_idx: int, p_idx: int, k_slice: torch.Tensor, v_slice: torch.Tensor, st):
        if "k_range_sum" not in st.extra:
            st.extra["k_range_sum"] = torch.zeros_like(st.prompt_abs_q)
            st.extra["k_range_pages"] = 0
        if p_idx <= max(8, _p_cal_for(st) + 1) or cfg.kc_mode == "periodic_1024":
            kr = (k_slice[0].float().amax(dim=1) - k_slice[0].float().amin(dim=1)).to(st.prompt_abs_q.device)
            st.extra["k_range_sum"][l_idx] += kr
            if l_idx == n_layers - 1:
                st.extra["k_range_pages"] += 1

        p_cal = _p_cal_for(st)
        if cfg.kc_mode in ("prompt_fp16", "prompt_int8"):
            pmap = _ensure_prompt_map(st)
            k_hat = quantize_k_by_level_map(k_slice, pmap[l_idx], cfg.group_size)
        elif cfg.kc_mode == "tcal_forward":
            if p_idx < p_cal:
                pmap = _ensure_prompt_map(st)
                k_hat = quantize_k_by_level_map(k_slice, pmap[l_idx], cfg.group_size)
            elif p_idx == p_cal and "cal_k_map" not in st.extra:
                k_hat = k_slice  # quantized immediately in post_page_fn across all 32 layers
            else:
                k_hat = quantize_k_by_level_map(k_slice, st.extra["cal_k_map"][l_idx], cfg.group_size)
        elif cfg.kc_mode == "tcal_refresh":
            if p_idx <= p_cal and "cal_k_map" not in st.extra:
                k_hat = k_slice  # pages 0..p_cal quantized together in post_page_fn at p_cal!
            else:
                k_hat = quantize_k_by_level_map(k_slice, st.extra["cal_k_map"][l_idx], cfg.group_size)
        elif cfg.kc_mode == "periodic_1024":
            if p_idx == 0 or "per_k_map" not in st.extra:
                st.extra["per_k_map"] = _ensure_prompt_map(st)
            k_hat = quantize_k_by_level_map(k_slice, st.extra["per_k_map"][l_idx], cfg.group_size)
        else:
            raise ValueError(f"Unknown kc_mode: {cfg.kc_mode}")

        v_hat = _quant_v_online(l_idx, p_idx, v_slice, st)
        return k_hat, v_hat

    def post_page_fn(cache, loc_row: int, completed_p_idx: int, sink: int, page_size: int, st) -> None:
        p_cal = _p_cal_for(st, sink=sink, page_size=page_size)

        # 1. Calibrate K level map at p_cal for KC-1 / KC-2
        if cfg.kc_mode in ("tcal_forward", "tcal_refresh") and completed_p_idx == p_cal and "cal_k_map" not in st.extra:
            if not use_decode_q:
                q_cal = st.prompt_abs_q
            elif st.decode_abs_q_cnt > 0:
                q_dec = st.decode_abs_q_sum / float(st.decode_abs_q_cnt)
                q_cal = 0.35 * st.prompt_abs_q + 0.65 * q_dec
            else:
                q_cal = st.ema_abs_q
            kr_avg = st.extra["k_range_sum"] / float(max(st.extra.get("k_range_pages", 1), 1))
            h_online = None
            if st.extra.get("online_head_lr_cnt", 0) > 0:
                h_online = st.extra["online_head_lr_sum"] / float(st.extra["online_head_lr_cnt"])

            cmap = build_k_level_map(
                q_cal,
                kr_avg,
                kh_mode=cfg.kh_mode,
                target_k_bits=cfg.k_target_bits,
                use_fp16_top_tier=use_fp16,
                k_int8_frac=cfg.k_int8_frac, normalize_channels=cfg.normalize_channels,
                offline_head_prior=offline_head_prior,
                online_head_mass=h_online,
            )
            st.extra["cal_k_map"] = cmap
            start_p = 0 if cfg.kc_mode == "tcal_refresh" else p_cal
            for prev_p in range(start_p, p_cal + 1):
                ps = st.left_pad + sink + prev_p * page_size
                pe = ps + page_size
                for l_idx in range(n_layers):
                    ks = cache.layers[l_idx].keys[loc_row : loc_row + 1, :, ps:pe, :]
                    cache.layers[l_idx].keys[loc_row : loc_row + 1, :, ps:pe, :] = quantize_k_by_level_map(
                        ks, cmap[l_idx], cfg.group_size
                    )

        # 2. Periodic 1024-token recalibration (KC-3)
        if cfg.kc_mode == "periodic_1024" and completed_p_idx > 0 and completed_p_idx % 8 == 0:
            q_cal = 0.30 * st.prompt_abs_q + 0.70 * st.ema_abs_q
            kr_avg = st.extra["k_range_sum"] / float(max(st.extra.get("k_range_pages", 1), 1))
            h_online = None
            if st.extra.get("online_head_lr_cnt", 0) > 0:
                h_online = st.extra["online_head_lr_sum"] / float(st.extra["online_head_lr_cnt"])
            st.extra["per_k_map"] = build_k_level_map(
                q_cal,
                kr_avg,
                kh_mode=cfg.kh_mode,
                target_k_bits=cfg.k_target_bits,
                use_fp16_top_tier=False,
                k_int8_frac=cfg.k_int8_frac, normalize_channels=cfg.normalize_channels,
                offline_head_prior=offline_head_prior,
                online_head_mass=h_online,
            )

        # 3. Delayed INT4 -> INT2 staging demotion (VP-4)
        if cfg.vp_mode in ("staging_1k_iso", "staging_1k_ceil"):
            demote_p = completed_p_idx - cfg.staging_pages
            if demote_p >= 0:
                ds = st.left_pad + sink + demote_p * page_size
                de = ds + page_size
                hist_tiles = max(0, cfg.v_int4_tiles - 2) if cfg.vp_mode == "staging_1k_iso" else cfg.v_int4_tiles
                hits_dict = st.extra.get("tok_attn_hits", {})
                p_hits = hits_dict.pop(demote_p, None)
                for l_idx in range(n_layers):
                    vs = cache.layers[l_idx].values[loc_row : loc_row + 1, :, ds:de, :]
                    lh = p_hits[l_idx] if p_hits is not None else None
                    cache.layers[l_idx].values[loc_row : loc_row + 1, :, ds:de, :] = quantize_v_tile32(
                        vs,
                        wo_norms[l_idx],
                        wo_perm[l_idx],
                        wo_invperm[l_idx],
                        wo_block_w[l_idx],
                        vp_mode="staging_1k_iso",
                        n_int4_tiles=hist_tiles,
                        group_attn_hits=lh,
                        group_size=cfg.group_size,
                    )
        else:
            # Free old hit entries to keep dict tiny
            hits_dict = st.extra.get("tok_attn_hits", None)
            if hits_dict is not None and completed_p_idx - 2 in hits_dict:
                hits_dict.pop(completed_p_idx - 2, None)

    need_q_ema = cfg.kc_mode in ("tcal_forward", "tcal_refresh", "periodic_1024")
    need_attn = (cfg.kh_mode in ("online_tcal", "fusion")) or (
        cfg.vp_mode in ("reswin_hit", "staging_1k_iso", "staging_1k_ceil")
    )
    q_max_step = 32768 if cfg.kc_mode == "periodic_1024" else (cfg.t_cal + 256)
    flags = {
        "track_online_q_ema": need_q_ema,
        "online_q_max_step": q_max_step,
        "track_online_attn_hits": need_attn,
    }
    return quant_page_fn, post_page_fn, flags


def make_kivi_online_fns(bits: int = 3, group_size: int = 32):
    """Build uniform KIVI-style `(quant_page_fn, None, flags)` (per-channel K + per-token V)."""
    def quant_page_fn(l_idx: int, p_idx: int, k_slice: torch.Tensor, v_slice: torch.Tensor, st):
        del l_idx, p_idx, st
        return quantize_k_time_grouped(k_slice, bits, group_size), quantize_v_uniform(v_slice, bits, group_size)

    return quant_page_fn, None, {
        "track_online_q_ema": False,
        "online_q_max_step": 0,
        "track_online_attn_hits": False,
    }


