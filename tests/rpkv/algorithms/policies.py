"""Experimental online policies. Does not modify sweet_271 or default torch backend."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cot_kvguard.cot_kvguard import (
    CoTKVGuardConfig,
    build_k_level_map,
    make_online_policy_fns,
    quantize_k_by_level_map,
    quantize_v_tile32,
    quantize_v_uniform,
    quantize_v_unstructured_token_payload,
    precompute_wo_sorted_blocks,
)
from cot_kvguard.presets import sweet_271

from .maps import build_k_level_map_rpkv
from .prompt_only import head_weight_for_experiment

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "tests/rpkv/artifacts"

INTERPRETATION = {
    "A0_vs_A1-delayed": "Q source only (mixed Q vs Prompt Q); lifecycle and K-range window aligned",
    "A1-delayed_vs_A1": "Prompt-only Deployment Transition (NOT pure timing); K-range window and quant timing both change",
    "A1_vs_A2-floor": "Prior construction difference (sweet prior vs N=8 length_order raw); NOT sample-size effect alone",
    "A2-floor_vs_A2": "Head-weight floor only",
    "A2_vs_A3": "EB shrinkage only",
    "A1-delayed_vs_A1-delayed-prompt-range": "K-range window only; map still at t_cal=512",
}


def load_prior(name: str) -> torch.Tensor:
    path = ART / name
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        return obj["head_prior"].float()
    return obj.float()


def experiment_specs() -> dict[str, dict[str, Any]]:
    return {
        "A0": {
            "offline_prior": "sweet271_offline_head_prior.pt",
            "head_weight": "sweet_floor_sqrt",
            "k_q_aware": "0.35_prompt_plus_0.65_decode",
            "kc_mode": "tcal_refresh",
            "t_cal": 512,
            "lifecycle": "a0",
            "v": "write_payload",
        },
        "A1-delayed": {
            "offline_prior": "sweet271_offline_head_prior.pt",
            "head_weight": "sweet_floor_sqrt",
            "k_q_aware": "prompt_only",
            "kc_mode": "a1_delayed",
            "t_cal": 512,
            "k_range": "through_tcal",
            "lifecycle": "delayed_refresh",
            "v": "write_payload",
            "interpretation": INTERPRETATION["A0_vs_A1-delayed"],
        },
        "A1": {
            "offline_prior": "sweet271_offline_head_prior.pt",
            "head_weight": "sweet_floor_sqrt",
            "k_q_aware": "prompt_only",
            "kc_mode": "prompt_only_immediate",
            "t_cal": 0,
            "k_range": "prompt",
            "lifecycle": "immediate",
            "v": "write_payload",
            "interpretation": INTERPRETATION["A1-delayed_vs_A1"],
        },
        "A2-floor": {
            "offline_prior": "raw_prior_n8.pt",
            "head_weight": "sweet_floor_sqrt",
            "k_q_aware": "prompt_only",
            "kc_mode": "prompt_only_immediate",
            "t_cal": 0,
            "lifecycle": "immediate",
            "v": "write_payload",
            "interpretation": INTERPRETATION["A1_vs_A2-floor"],
        },
        "A2": {
            "offline_prior": "raw_prior_n8.pt",
            "head_weight": "sqrt_mean_norm",
            "k_q_aware": "prompt_only",
            "kc_mode": "prompt_only_immediate",
            "t_cal": 0,
            "lifecycle": "immediate",
            "v": "write_payload",
            "interpretation": INTERPRETATION["A2-floor_vs_A2"],
        },
        "A3": {
            "offline_prior": "eb_prior_n8.pt",
            "head_weight": "sqrt_mean_norm",
            "k_q_aware": "prompt_only",
            "kc_mode": "prompt_only_immediate",
            "t_cal": 0,
            "lifecycle": "immediate",
            "v": "write_payload",
            "interpretation": INTERPRETATION["A2_vs_A3"],
        },
        "A1-delayed-prompt-range": {
            "offline_prior": "sweet271_offline_head_prior.pt",
            "head_weight": "sweet_floor_sqrt",
            "k_q_aware": "prompt_only",
            "kc_mode": "a1_delayed_prompt_range",
            "t_cal": 512,
            "k_range": "prompt",
            "lifecycle": "delayed_refresh",
            "v": "write_payload",
            "teacher_forcing_only": True,
            "interpretation": INTERPRETATION["A1-delayed_vs_A1-delayed-prompt-range"],
        },
    }


def _base_cfg() -> CoTKVGuardConfig:
    return sweet_271()


def make_experiment_policy(
    exp_id: str,
    wo_norms: torch.Tensor,
    *,
    prior: torch.Tensor | None = None,
):
    """Return (quant_page_fn, post_page_fn, flags) for run_batched_paged_rollout."""
    specs = experiment_specs()
    if exp_id not in specs:
        raise ValueError(f"unknown exp_id {exp_id}")
    spec = specs[exp_id]
    prior = prior if prior is not None else load_prior(spec["offline_prior"])
    weight = head_weight_for_experiment(exp_id if exp_id != "A1-delayed-prompt-range" else "A1-delayed", prior)

    if exp_id == "A0":
        return make_online_policy_fns(_base_cfg(), wo_norms, prior)

    if spec["kc_mode"] in ("a1_delayed", "a1_delayed_prompt_range"):
        return _make_delayed_prompt_q_policy(
            wo_norms, prior, weight,
            prompt_range_only=(spec["kc_mode"] == "a1_delayed_prompt_range"),
            t_cal=int(spec["t_cal"]),
        )

    if spec["kc_mode"] == "prompt_only_immediate":
        return _make_immediate_prompt_policy(wo_norms, prior, weight)

    raise ValueError(f"unsupported kc_mode {spec['kc_mode']}")


def _make_delayed_prompt_q_policy(
    wo_norms: torch.Tensor,
    prior: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    prompt_range_only: bool,
    t_cal: int = 512,
):
    """A1-delayed / A1-delayed-prompt-range: Prompt Q, map@t_cal, refresh like A0."""
    cfg = replace(_base_cfg(), kc_mode="tcal_refresh", t_cal=t_cal)
    wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)
    n_layers = int(wo_norms.shape[0])

    def _p_cal_for(st, sink: int = 32, page_size: int = 128) -> int:
        return max(0, (max(0, st.prompt_len - sink) + cfg.t_cal) // page_size - 1)

    def _quant_v(l_idx, p_idx, v_slice, st):
        return quantize_v_tile32(
            v_slice, wo_norms[l_idx], wo_perm[l_idx], wo_invperm[l_idx], wo_block_w[l_idx],
            vp_mode="write_payload", n_int4_tiles=cfg.v_int4_tiles, group_size=cfg.group_size,
        )

    def quant_page_fn(l_idx, p_idx, k_slice, v_slice, st):
        if "k_range_sum" not in st.extra:
            st.extra["k_range_sum"] = torch.zeros_like(st.prompt_abs_q)
            st.extra["k_range_pages"] = 0
            st.extra["prompt_k_range_sum"] = torch.zeros_like(st.prompt_abs_q)
            st.extra["prompt_k_range_pages"] = 0
        p_cal = _p_cal_for(st)
        # Always accumulate through t_cal like A0 for through_tcal mode
        if p_idx <= max(8, p_cal + 1):
            kr = (k_slice[0].float().amax(dim=1) - k_slice[0].float().amin(dim=1)).to(st.prompt_abs_q.device)
            st.extra["k_range_sum"][l_idx] += kr
            if l_idx == n_layers - 1:
                st.extra["k_range_pages"] += 1
        # Prompt pages only (pages whose tokens are within prompt)
        prompt_pages = max(0, (max(0, st.prompt_len - 32) + 127) // 128)
        if p_idx < prompt_pages:
            kr = (k_slice[0].float().amax(dim=1) - k_slice[0].float().amin(dim=1)).to(st.prompt_abs_q.device)
            st.extra["prompt_k_range_sum"][l_idx] += kr
            if l_idx == n_layers - 1:
                st.extra["prompt_k_range_pages"] += 1

        if p_idx <= p_cal and "cal_k_map" not in st.extra:
            k_hat = k_slice
        else:
            k_hat = quantize_k_by_level_map(k_slice, st.extra["cal_k_map"][l_idx], cfg.group_size)
        return k_hat, _quant_v(l_idx, p_idx, v_slice, st)

    def post_page_fn(cache, loc_row, completed_p_idx, sink, page_size, st):
        p_cal = _p_cal_for(st, sink=sink, page_size=page_size)
        if completed_p_idx == p_cal and "cal_k_map" not in st.extra:
            q_cal = st.prompt_abs_q  # Prompt Q only
            if prompt_range_only:
                kr_avg = st.extra["prompt_k_range_sum"] / float(max(st.extra.get("prompt_k_range_pages", 1), 1))
            else:
                kr_avg = st.extra["k_range_sum"] / float(max(st.extra.get("k_range_pages", 1), 1))
            # Use official build_k_level_map with offline prior path, but override
            # channel scores via constructing with head weight through offline prior
            # by passing prior and letting kh_mode=offline_prior. For floor vs sqrt
            # we need custom weight: use build_k_level_map_rpkv.
            cmap = build_k_level_map_rpkv(
                q_cal, kr_avg, head_weight,
                target_k_bits=cfg.k_target_bits, k_int8_frac=cfg.k_int8_frac,
            )
            st.extra["cal_k_map"] = cmap
            st.extra["r_prompt"] = (
                st.extra["prompt_k_range_sum"] / float(max(st.extra.get("prompt_k_range_pages", 1), 1))
            ).detach().cpu()
            st.extra["r_decode_window"] = (
                st.extra["k_range_sum"] / float(max(st.extra.get("k_range_pages", 1), 1))
            ).detach().cpu()
            for prev_p in range(0, p_cal + 1):
                ps = st.left_pad + sink + prev_p * page_size
                pe = ps + page_size
                for l_idx in range(n_layers):
                    ks = cache.layers[l_idx].keys[loc_row:loc_row + 1, :, ps:pe, :]
                    cache.layers[l_idx].keys[loc_row:loc_row + 1, :, ps:pe, :] = quantize_k_by_level_map(
                        ks, cmap[l_idx], cfg.group_size
                    )

    flags = {
        "track_online_q_ema": True,
        "online_q_max_step": t_cal + 256,
        "track_online_attn_hits": False,
    }
    return quant_page_fn, post_page_fn, flags


def _make_immediate_prompt_policy(wo_norms, prior, head_weight):
    """A1 / A2-floor / A2 / A3: freeze map at end of prefill via prompt_int8-like path.

    We emulate immediate by using kc_mode prompt_int8 semantics with custom map
    built from prompt_abs_q + init_k_range and RPKV/sweet head weights.
    """
    cfg = replace(_base_cfg(), kc_mode="prompt_int8", t_cal=0)
    wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)

    def _ensure_map(st):
        if "prompt_k_map" not in st.extra:
            st.extra["prompt_k_map"] = build_k_level_map_rpkv(
                st.prompt_abs_q,
                st.extra["init_k_range"],
                head_weight,
                target_k_bits=cfg.k_target_bits,
                k_int8_frac=cfg.k_int8_frac,
            )
            st.extra["cal_k_map"] = st.extra["prompt_k_map"]
            st.extra["k_map_frozen"] = True
            st.extra["r_prompt"] = st.extra["init_k_range"].detach().cpu()
        return st.extra["prompt_k_map"]

    def quant_page_fn(l_idx, p_idx, k_slice, v_slice, st):
        pmap = _ensure_map(st)
        k_hat = quantize_k_by_level_map(k_slice, pmap[l_idx], cfg.group_size)
        v_hat = quantize_v_tile32(
            v_slice, wo_norms[l_idx], wo_perm[l_idx], wo_invperm[l_idx], wo_block_w[l_idx],
            vp_mode="write_payload", n_int4_tiles=cfg.v_int4_tiles, group_size=cfg.group_size,
        )
        return k_hat, v_hat

    def post_page_fn(cache, loc_row, completed_p_idx, sink, page_size, st):
        # Map already frozen on first page; nothing to refresh.
        return None

    flags = {
        "track_online_q_ema": False,
        "online_q_max_step": 0,
        "track_online_attn_hits": False,
    }
    return quant_page_fn, post_page_fn, flags
