"""Paper ablations around frozen sweet_271. Does NOT modify presets.sweet_271 formulas.

Exp1 iso-budget: Full / K1 / K2 / V1 / V2
Exp2 bit-decomp: BF16 / K-only / V-only / KV(=Full)
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from cot_kvguard.bit_budget import summarize_k_level_map, summarize_v_tile32_scheme
from cot_kvguard.cot_kvguard import (
    make_online_policy_fns,
    make_probe_policy_fns,
    precompute_wo_sorted_blocks,
    quantize_v_tile32,
)
from cot_kvguard.presets import sweet_271

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "tests/rpkv/artifacts"
PAPER_EXPS = ("Full", "K1", "K2", "V1", "V2", "BF16", "K-only", "V-only", "KV")

METRIC_SPEC = {
    "primary": "delta_nll",
    "logit_kl": {
        "direction": "KL(P_ref || P_exp)",
        "reference": "BF16 teacher-forced trajectory at same positions",
        "token_agg": "equal mean over eval positions",
        "approximation": "top-64 support from reference distribution",
    },
    "attention_output_mse": {
        "definition": "mean MSE(attn_out_exp, attn_out_ref) over probe layers/queries",
        "probe_layers": "oracle attn_probe_ref layers",
    },
    "long_range": "long_range_attn_recall (top-5% mass overlap, dist>512)",
    "a0_early_decode_q": "Ground-truth teacher-forced prefix (early512_abs_q), NOT model samples",
    "iso_budget_note": "Exp1 keeps k_target_bits/v_int4_tiles; Exp2 deliberately changes effective bits",
}


def load_sweet_prior() -> torch.Tensor:
    obj = torch.load(ART / "sweet271_offline_head_prior.pt", map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        return obj["head_prior"].float()
    return obj.float()


def paper_experiment_specs() -> dict[str, dict[str, Any]]:
    return {
        "Full": {"family": "exp1", "alias": "KV", "desc": "sweet_271 full"},
        "K1": {"family": "exp1", "desc": "no head prior (kh_mode=equal)"},
        "K2": {"family": "exp1", "desc": "no Q-aware (q_abs=ones)"},
        "V1": {"family": "exp1", "desc": "no W_O (wo_norms=ones, write_payload)"},
        "V2": {"family": "exp1", "desc": "no write payload (vp_mode=wo_channel)"},
        "BF16": {"family": "exp2", "desc": "K/V bypass"},
        "K-only": {"family": "exp2", "desc": "sweet K + BF16 V"},
        "V-only": {"family": "exp2", "desc": "BF16 K + sweet V"},
        "KV": {"family": "exp2", "alias_of": "Full", "desc": "same as Full"},
    }


def nominal_budget_report() -> dict:
    """Iso-budget nominal bits for Exp1 (independent of which channels selected)."""
    cfg = sweet_271()
    v_data, v_eff = summarize_v_tile32_scheme(cfg.v_int4_tiles, group_size=cfg.group_size)
    return {
        "k_target_bits": cfg.k_target_bits,
        "k_int8_frac": cfg.k_int8_frac,
        "v_int4_tiles": cfg.v_int4_tiles,
        "v_data_bits": v_data,
        "v_effective_bits_meta": v_eff,
        "avg_nominal_kv_data_bits": (cfg.k_target_bits + v_data) / 2.0,
        "forbidden": ["homog_int2", "change_v_int4_tiles", "change_k_target_bits"],
    }


def _k2_ones_oracle(ref_pack: dict) -> dict:
    ora = dict(ref_pack["oracle"])
    for key in (
        "prompt_abs_q",
        "early256_abs_q",
        "early512_abs_q",
        "early1024_abs_q",
        "prefix_page_abs_q",
        "future_all_abs_q",
        "calib_response_q2",
    ):
        if key in ora and torch.is_tensor(ora[key]):
            ora[key] = torch.ones_like(ora[key])
    return {**ref_pack, "oracle": ora}


def _wrap_probe_ref(page_fn, post_fn, map_fn, transform_ref: Callable[[dict], dict]):
    def page_quant_fn(l_idx, p_idx, k_slice, v_slice, ref_pack):
        return page_fn(l_idx, p_idx, k_slice, v_slice, transform_ref(ref_pack))

    def post_page_hook(cache, completed_p_idx, sink, page_size, ref_pack):
        if post_fn is None:
            return
        return post_fn(cache, completed_p_idx, sink, page_size, transform_ref(ref_pack))

    def get_sample_map(ref_pack):
        return map_fn(transform_ref(ref_pack))

    return page_quant_fn, post_page_hook, get_sample_map


def _bypass_probe(quantize_k: bool, quantize_v: bool, base_page, base_post, base_map):
    def page_quant_fn(l_idx, p_idx, k_slice, v_slice, ref_pack):
        k_hat, v_hat = base_page(l_idx, p_idx, k_slice, v_slice, ref_pack)
        if not quantize_k:
            k_hat = k_slice
        if not quantize_v:
            v_hat = v_slice
        return k_hat, v_hat

    def post_page_hook(cache, completed_p_idx, sink, page_size, ref_pack):
        if not quantize_k:
            # Skip K refresh; still allow V-only post if needed (sweet post only refreshes K)
            return
        if base_post is not None:
            base_post(cache, completed_p_idx, sink, page_size, ref_pack)

    return page_quant_fn, post_page_hook, base_map


def make_paper_probe_policy(
    exp_id: str,
    wo_norms: torch.Tensor,
    frozen_maps: dict[str, dict] | None = None,
):
    if exp_id not in PAPER_EXPS:
        raise ValueError(f"unknown paper exp {exp_id}; expected {PAPER_EXPS}")
    if exp_id == "KV":
        exp_id = "Full"
    prior = load_sweet_prior()
    cfg = sweet_271()

    if exp_id == "BF16":
        def page_quant_fn(l_idx, p_idx, k_slice, v_slice, ref_pack):
            return k_slice, v_slice

        def post_page_hook(cache, completed_p_idx, sink, page_size, ref_pack):
            return None

        def get_sample_map(ref_pack):
            if frozen_maps is not None and ref_pack["trace_id"] in frozen_maps:
                return frozen_maps[ref_pack["trace_id"]]["cal_map"]
            L, H, D = wo_norms.shape[0], wo_norms.shape[1], 128
            return np.ones((L, H, D), dtype=np.int64)  # sentinel; unused

        return page_quant_fn, post_page_hook, get_sample_map

    if exp_id == "K1":
        cfg = replace(cfg, kh_mode="equal")
        return make_probe_policy_fns(cfg, wo_norms, prior, frozen_maps=frozen_maps)

    if exp_id == "V2":
        cfg = replace(cfg, vp_mode="wo_channel")
        return make_probe_policy_fns(cfg, wo_norms, prior, frozen_maps=frozen_maps)

    if exp_id == "V1":
        flat_wo = torch.ones_like(wo_norms)
        return make_probe_policy_fns(cfg, flat_wo, prior, frozen_maps=frozen_maps)

    if exp_id == "K2":
        page_fn, post_fn, map_fn = make_probe_policy_fns(cfg, wo_norms, prior, frozen_maps=frozen_maps)
        return _wrap_probe_ref(page_fn, post_fn, map_fn, _k2_ones_oracle)

    if exp_id == "Full":
        return make_probe_policy_fns(cfg, wo_norms, prior, frozen_maps=frozen_maps)

    if exp_id == "K-only":
        page_fn, post_fn, map_fn = make_probe_policy_fns(cfg, wo_norms, prior, frozen_maps=frozen_maps)
        return _bypass_probe(True, False, page_fn, post_fn, map_fn)

    if exp_id == "V-only":
        page_fn, post_fn, map_fn = make_probe_policy_fns(cfg, wo_norms, prior, frozen_maps=frozen_maps)
        return _bypass_probe(False, True, page_fn, post_fn, map_fn)

    raise ValueError(exp_id)


def make_paper_online_policy(exp_id: str, wo_norms: torch.Tensor):
    if exp_id not in PAPER_EXPS:
        raise ValueError(exp_id)
    if exp_id == "KV":
        exp_id = "Full"
    prior = load_sweet_prior()
    cfg = sweet_271()

    if exp_id == "BF16":
        def quant_page_fn(l_idx, p_idx, k_slice, v_slice, st):
            return k_slice, v_slice

        def post_page_fn(cache, loc_row, completed_p_idx, sink, page_size, st):
            return None

        flags = {"track_online_q_ema": False, "track_online_attn_hits": False}
        return quant_page_fn, post_page_fn, flags

    if exp_id == "K1":
        return make_online_policy_fns(replace(cfg, kh_mode="equal"), wo_norms, prior)
    if exp_id == "V2":
        return make_online_policy_fns(replace(cfg, vp_mode="wo_channel"), wo_norms, prior)
    if exp_id == "V1":
        return make_online_policy_fns(cfg, torch.ones_like(wo_norms), prior)
    if exp_id == "Full":
        return make_online_policy_fns(cfg, wo_norms, prior)

    if exp_id == "K2":
        # Wrap online: force ones Q at calibration time by zeroing decode contribution
        # and replacing prompt_abs_q when building map.
        quant, post, flags = make_online_policy_fns(cfg, wo_norms, prior)

        def post_page_fn(cache, loc_row, completed_p_idx, sink, page_size, st):
            # Temporarily replace Q stats with ones for map build inside original post
            saved_prompt = st.prompt_abs_q
            saved_sum = st.decode_abs_q_sum
            saved_cnt = st.decode_abs_q_cnt
            saved_ema = st.ema_abs_q
            st.prompt_abs_q = torch.ones_like(saved_prompt)
            st.decode_abs_q_sum = torch.ones_like(saved_sum)
            st.decode_abs_q_cnt = 1
            st.ema_abs_q = torch.ones_like(saved_ema)
            try:
                post(cache, loc_row, completed_p_idx, sink, page_size, st)
            finally:
                st.prompt_abs_q = saved_prompt
                st.decode_abs_q_sum = saved_sum
                st.decode_abs_q_cnt = saved_cnt
                st.ema_abs_q = saved_ema

        return quant, post_page_fn, flags

    if exp_id == "K-only":
        quant, post, flags = make_online_policy_fns(cfg, wo_norms, prior)

        def quant_page_fn(l_idx, p_idx, k_slice, v_slice, st):
            k_hat, _v_hat = quant(l_idx, p_idx, k_slice, v_slice, st)
            return k_hat, v_slice  # sweet K, BF16 V

        return quant_page_fn, post, flags

    if exp_id == "V-only":
        # Do not call Full K path (needs cal_k_map/post refresh). Only sweet V.
        wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)

        def quant_page_fn(l_idx, p_idx, k_slice, v_slice, st):
            v_hat = quantize_v_tile32(
                v_slice,
                wo_norms[l_idx],
                wo_perm[l_idx],
                wo_invperm[l_idx],
                wo_block_w[l_idx],
                vp_mode="write_payload",
                n_int4_tiles=cfg.v_int4_tiles,
                group_size=cfg.group_size,
            )
            return k_slice, v_hat

        def post_page_fn(cache, loc_row, completed_p_idx, sink, page_size, st):
            return None

        flags = {
            "track_online_q_ema": False,
            "track_online_attn_hits": False,
        }
        return quant_page_fn, post_page_fn, flags

    raise ValueError(exp_id)


def verify_iso_budget_labels() -> dict:
    """Static labels proving Exp1 does not change nominal tile/bit quotas."""
    cfg = sweet_271()
    rows = []
    for exp in ("Full", "K1", "K2", "V1", "V2"):
        c = cfg
        if exp == "K1":
            c = replace(cfg, kh_mode="equal")
        if exp == "V2":
            c = replace(cfg, vp_mode="wo_channel")
        v_data, _ = summarize_v_tile32_scheme(c.v_int4_tiles, group_size=c.group_size)
        rows.append({
            "exp": exp,
            "k_target_bits": c.k_target_bits,
            "k_int8_frac": c.k_int8_frac,
            "v_int4_tiles": c.v_int4_tiles,
            "v_data_bits": v_data,
            "kh_mode": c.kh_mode,
            "vp_mode": c.vp_mode if exp != "V1" else "write_payload+flat_wo",
            "q_aware": exp != "K2",
        })
    return {"exp1_iso_budget": rows, "nominal": nominal_budget_report()}
