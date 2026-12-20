"""Probe-path policies for teacher-forcing. Early-decode Q comes from GT prefix."""
from __future__ import annotations

from dataclasses import replace

import torch

from cot_kvguard.cot_kvguard import (
    build_k_level_map,
    make_probe_policy_fns,
    quantize_k_by_level_map,
    quantize_v_tile32,
    precompute_wo_sorted_blocks,
)
from cot_kvguard.presets import sweet_271
from cot_kvguard.probe_runner import get_cache_kv

from .maps import build_k_level_map_rpkv
from .policies import experiment_specs, load_prior
from .prompt_only import head_weight_for_experiment


METRIC_SPEC = {
    "primary": "delta_nll",
    "logit_kl": {
        "direction": "KL(P_ref || P_exp)",
        "reference": "BF16 teacher-forced trajectory at same positions",
        "token_agg": "equal mean over eval positions",
        "approximation": "top-64 support from reference distribution",
    },
    "attention_kl_proxy": {
        "metric_in_probe": "attn_jsd and long_range_attn_recall",
        "note": "Full per-head KL(P_ref||P_exp) optional; probe reports JSD mean over heads",
        "head_agg": "equal mean over query-head groups (GQA mean over G then Hkv)",
    },
    "a0_early_decode_q": "Ground-truth teacher-forced prefix (early512_abs_q), NOT model samples",
}


def make_probe_experiment_policy(exp_id: str, wo_norms: torch.Tensor):
    specs = experiment_specs()
    if exp_id not in specs:
        raise ValueError(exp_id)
    spec = specs[exp_id]
    prior = load_prior(spec["offline_prior"])
    wid = "A1-delayed" if exp_id == "A1-delayed-prompt-range" else exp_id
    weight = head_weight_for_experiment(wid, prior)
    cfg = sweet_271()

    if exp_id == "A0":
        return make_probe_policy_fns(cfg, wo_norms, prior)

    wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)
    state: dict = {}

    def _maps(ref_pack):
        tid = ref_pack["trace_id"]
        if tid in state:
            return state[tid]
        ora = ref_pack["oracle"]
        sink = ref_pack["sink"]
        p_sz = ref_pack["page_size"]
        n_pages = max(1, ref_pack["n_full_pages"])
        t_cal = int(spec.get("t_cal") or 0)
        raw_p_cal = max(0, (max(0, ref_pack["prompt_len"] - sink) + max(t_cal, 0)) // p_sz - 1)
        p_cal = min(n_pages - 1, raw_p_cal)

        prompt_pages = max(1, (max(0, ref_pack["prompt_len"] - sink) + p_sz - 1) // p_sz)
        prompt_pages = min(prompt_pages, n_pages)
        r_prompt = ora["page_k_range"][:, :prompt_pages].mean(dim=1)
        r_through = ora["page_k_range"][:, : p_cal + 1].mean(dim=1)

        if spec["kc_mode"] in ("a1_delayed", "a1_delayed_prompt_range"):
            q_cal = ora["prompt_abs_q"]  # Prompt Q only; A0 would use early512 from GT
            kr = r_prompt if spec["kc_mode"] == "a1_delayed_prompt_range" else r_through
            cal_map = build_k_level_map_rpkv(
                q_cal, kr, weight, target_k_bits=cfg.k_target_bits, k_int8_frac=cfg.k_int8_frac
            )
            info = {"p_cal": p_cal, "cal_map": cal_map, "mode": "delayed", "r_prompt": r_prompt, "r_through": r_through}
        else:
            # immediate prompt-only
            cal_map = build_k_level_map_rpkv(
                ora["prompt_abs_q"], r_prompt, weight,
                target_k_bits=cfg.k_target_bits, k_int8_frac=cfg.k_int8_frac,
            )
            info = {"p_cal": -1, "cal_map": cal_map, "mode": "immediate", "r_prompt": r_prompt, "r_through": r_through}
        state[tid] = info
        return info

    def page_quant_fn(l_idx, p_idx, k_slice, v_slice, ref_pack):
        info = _maps(ref_pack)
        if info["mode"] == "delayed" and p_idx < info["p_cal"]:
            k_hat = k_slice
        else:
            k_hat = quantize_k_by_level_map(k_slice, info["cal_map"][l_idx], cfg.group_size)
        v_hat = quantize_v_tile32(
            v_slice, wo_norms[l_idx], wo_perm[l_idx], wo_invperm[l_idx], wo_block_w[l_idx],
            vp_mode="write_payload", n_int4_tiles=cfg.v_int4_tiles, group_size=cfg.group_size,
        )
        return k_hat, v_hat

    def post_page_hook(cache, completed_p_idx, sink, page_size, ref_pack):
        info = _maps(ref_pack)
        if info["mode"] != "delayed":
            return
        p_cal = info["p_cal"]
        if completed_p_idx == p_cal and p_cal > 0:
            n_layers = wo_norms.shape[0]
            for prev_p in range(p_cal):
                ps = sink + prev_p * page_size
                pe = ps + page_size
                for l_idx in range(n_layers):
                    k_cache, _ = get_cache_kv(cache, l_idx)
                    k_cache[:, :, ps:pe, :] = quantize_k_by_level_map(
                        k_cache[:, :, ps:pe, :], info["cal_map"][l_idx], cfg.group_size
                    )

    def sample_map_builder(ref_pack):
        return _maps(ref_pack)["cal_map"]

    return page_quant_fn, post_page_hook, sample_map_builder
