"""Direct vs Propagated attention effects for case-study stage B.

Propagated: end-to-end quantized model (frozen maps); error may alter later Q/K.
Direct: fix BF16 Q (and for V-direct, BF16 attention weights); replace only K or V.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from cot_kvguard.cot_kvguard import (
    precompute_wo_sorted_blocks,
    quantize_k_by_level_map,
    quantize_v_tile32,
)
from cot_kvguard.presets import sweet_271
from cot_kvguard.probe_runner import _build_page_spans, _rotary_fn_for_model, get_cache_kv


def select_checkpoints(
    *,
    prompt_len: int,
    seq_len: int,
    sink: int = 32,
    page_size: int = 128,
    first_flip_abs: int = -1,
    peak_kl_abs: int = -1,
    peak_dnll_abs: int = -1,
    dense_radius: int = 32,
    dense_stride: int = 8,
) -> list[dict]:
    """Sparse (early T, refresh, page seals) + dense around logit peaks."""
    pts: dict[int, set[str]] = {}

    def add(pos: int, tag: str):
        if pos < prompt_len or pos >= seq_len - 1:
            return
        pts.setdefault(int(pos), set()).add(tag)

    for t in (128, 256, 384, 512):
        add(prompt_len + t - 1, f"early_T{t}")  # query at abs pos predicting next

    # Absolute query positions at page boundaries after seal
    n_pages = max(0, (seq_len - sink) // page_size)
    for p in range(n_pages):
        pe = sink + (p + 1) * page_size - 1
        add(pe, f"page_seal_{p}")
        if p > 0 and (sink + p * page_size) % 512 < page_size:
            add(pe, "refresh_boundary_512")

    # p_cal-ish ~ prompt + 512
    add(min(seq_len - 2, sink + ((max(0, prompt_len - sink) + 512) // page_size) * page_size - 1), "tcal_region")

    for center, name in (
        (first_flip_abs, "first_flip"),
        (peak_kl_abs, "peak_kl"),
        (peak_dnll_abs, "peak_delta_nll"),
    ):
        if center is None or center < 0:
            continue
        for d in range(-dense_radius, dense_radius + 1, dense_stride):
            add(center + d, f"dense_{name}")

    return [{"abs_pos": p, "tags": sorted(tags)} for p, tags in sorted(pts.items())]


def _attn_metrics(pr_ref: torch.Tensor, pr_q: torch.Tensor, attn_out_ref, attn_out_q, sink: int, q_pos: int) -> dict:
    """pr_* : [H_kv, T_keys] or [H_q, T]; compare on keys <= q_pos."""
    t = q_pos + 1
    pr_ref = pr_ref[..., :t].float()
    pr_q = pr_q[..., :t].float()
    p = pr_ref.clamp(min=1e-12)
    q = pr_q.clamp(min=1e-12)
    m = 0.5 * (p + q)
    jsd = 0.5 * ((p * (p.log() - m.log())).sum(dim=-1) + (q * (q.log() - m.log())).sum(dim=-1))
    # long-range mass retention
    keys = torch.arange(t)
    lr = (keys >= sink) & ((q_pos - keys) > 512)
    recall = 1.0
    if bool(lr.any()):
        pref = pr_ref.masked_fill(~lr.view(1, -1), 0.0)
        pq = pr_q.masked_fill(~lr.view(1, -1), 0.0)
        thresh = torch.quantile(pref, 0.95, dim=-1, keepdim=True)
        top = lr.view(1, -1) & (pref >= thresh) & (pref > 1e-5)
        if bool(top.any()):
            ref_mass = pref[top].sum().item()
            overlap = torch.minimum(pref[top], pq[top]).sum().item()
            if ref_mass > 1e-6:
                recall = overlap / ref_mass
    mse = 0.0
    if attn_out_ref is not None and attn_out_q is not None:
        mse = float(torch.mean((attn_out_ref.float() - attn_out_q.float()) ** 2).item())
    return {
        "attn_jsd": float(jsd.mean().item()),
        "long_range_attn_recall": float(recall),
        "attn_out_mse": mse,
    }


@torch.inference_mode()
def measure_propagated_and_direct(
    model,
    trace: dict,
    ref_pack: dict,
    *,
    wo_norms: torch.Tensor,
    frozen_info: dict,
    checkpoints: list[dict],
    probe_layers: tuple[int, ...] = (8, 16, 24, 30),
    page_quant_fn=None,
    post_page_hook=None,
    compute_direct: bool = True,
) -> dict:
    """One pass: BF16 bank for Direct; optional quantized pass for Propagated.

    Returns dict with keys direct_k, direct_v, propagated (if page_quant_fn given).
    Set compute_direct=False when only Propagated is needed (still builds BF16 bank for baselines).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    input_ids = trace["input_ids"].to(device)
    seq_len = int(input_ids.shape[1])
    sink = int(ref_pack["sink"])
    page_size = int(ref_pack["page_size"])
    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_q // n_kv
    head_dim = model.config.hidden_size // n_q
    scale = float(head_dim ** -0.5)
    apply_rotary = _rotary_fn_for_model(model)
    cfg = sweet_271()
    wo_perm, wo_invperm, wo_block_w = precompute_wo_sorted_blocks(wo_norms)
    cal_map = frozen_info["cal_map"]
    p_cal = int(frozen_info["p_cal"])

    q_positions = sorted({c["abs_pos"] for c in checkpoints})
    tag_map = {c["abs_pos"]: c["tags"] for c in checkpoints}

    from cot_kvguard.online_paged_quant import PreallocPrefixCache, set_fast_attn_implementation

    set_fast_attn_implementation(model)

    # --- BF16 cache + Q at checkpoints ---
    bf16_cache = PreallocPrefixCache(
        n_layers=n_layers,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        batch_size=1,
        init_capacity=seq_len + 16,
        max_capacity=seq_len + 16,
        dtype=dtype,
        device=device,
    )
    q_bank: dict[int, dict[int, torch.Tensor]] = {l: {} for l in probe_layers}
    spans = _build_page_spans(seq_len, sink, page_size)

    for start, end, _ in spans:
        need = [p for p in q_positions if start <= p < end]
        hooks = []
        captured = {}
        if need:
            def make_cap(l_idx: int):
                def h_fn(module, args, kwargs, output):
                    hidden = kwargs.get("hidden_states", args[0] if args else None)
                    pos_emb = kwargs.get("position_embeddings", None)
                    if hidden is None or pos_emb is None:
                        return
                    bsz, t_l, _ = hidden.shape
                    q = module.q_proj(hidden).view(bsz, t_l, n_q, head_dim).transpose(1, 2)
                    k_dummy = module.k_proj(hidden).view(bsz, t_l, n_kv, head_dim).transpose(1, 2)
                    cos, sin = pos_emb
                    q, _ = apply_rotary(q, k_dummy, cos, sin)
                    captured[l_idx] = q.detach()
                return h_fn

            for l_idx in probe_layers:
                hooks.append(
                    model.model.layers[l_idx].self_attn.register_forward_hook(
                        make_cap(l_idx), with_kwargs=True
                    )
                )
        out = model(input_ids=input_ids[:, start:end], past_key_values=bf16_cache, use_cache=True)
        del out
        for h in hooks:
            h.remove()
        for l_idx, q_span in captured.items():
            for p in need:
                q_bank[l_idx][p] = q_span[0, :, p - start, :].float().cpu()  # [H_q, D]

    # Materialize BF16 K/V pages quantized variants on CPU/GPU as needed
    def quant_k_page(l_idx: int, p_idx: int, k_slice: torch.Tensor) -> torch.Tensor:
        if p_idx < p_cal:
            # matches tcal_refresh buffer-then-refresh: after refresh all pages use cal_map
            pass
        return quantize_k_by_level_map(k_slice, cal_map[l_idx], cfg.group_size)

    def quant_v_page(l_idx: int, v_slice: torch.Tensor) -> torch.Tensor:
        return quantize_v_tile32(
            v_slice,
            wo_norms[l_idx],
            wo_perm[l_idx],
            wo_invperm[l_idx],
            wo_block_w[l_idx],
            vp_mode="write_payload",
            n_int4_tiles=cfg.v_int4_tiles,
            group_size=cfg.group_size,
        )

    # Precompute per-layer full-seq K/V bf16 and quantized (on device, float for matmul)
    # To save VRAM: compute metrics per checkpoint without storing all quantized caches.
    direct_k_rows = []
    direct_v_rows = []

    if compute_direct:
        for l_idx in probe_layers:
            k_bf16, v_bf16 = get_cache_kv(bf16_cache, l_idx)
            k_q = k_bf16.clone()
            v_q = v_bf16.clone()
            n_pages = max(0, (seq_len - sink) // page_size)
            for p_idx in range(n_pages):
                ps = sink + p_idx * page_size
                pe = ps + page_size
                k_q[:, :, ps:pe, :] = quant_k_page(l_idx, p_idx, k_bf16[:, :, ps:pe, :])
                v_q[:, :, ps:pe, :] = quant_v_page(l_idx, v_bf16[:, :, ps:pe, :])

            k_rep_b = k_bf16[0].repeat_interleave(n_groups, dim=0).float()
            v_rep_b = v_bf16[0].repeat_interleave(n_groups, dim=0).float()
            k_rep_q = k_q[0].repeat_interleave(n_groups, dim=0).float()
            v_rep_q = v_q[0].repeat_interleave(n_groups, dim=0).float()

            for q_pos in q_positions:
                if q_pos not in q_bank[l_idx]:
                    continue
                q_sel = q_bank[l_idx][q_pos].to(device).unsqueeze(1)  # [H_q, 1, D]
                t = q_pos + 1
                sc_b = torch.matmul(q_sel, k_rep_b[:, :t, :].transpose(-1, -2)) * scale
                sc_b.masked_fill_(torch.arange(t, device=device).view(1, 1, t) > q_pos, float("-inf"))
                a_b = torch.softmax(sc_b, dim=-1)
                out_b = torch.matmul(a_b, v_rep_b[:, :t, :])
                pr_b = a_b.view(n_kv, n_groups, 1, t).mean(dim=1).squeeze(1).cpu()

                sc_k = torch.matmul(q_sel, k_rep_q[:, :t, :].transpose(-1, -2)) * scale
                sc_k.masked_fill_(torch.arange(t, device=device).view(1, 1, t) > q_pos, float("-inf"))
                a_k = torch.softmax(sc_k, dim=-1)
                out_k = torch.matmul(a_k, v_rep_b[:, :t, :])
                pr_k = a_k.view(n_kv, n_groups, 1, t).mean(dim=1).squeeze(1).cpu()
                mk = _attn_metrics(pr_b, pr_k, out_b.cpu(), out_k.cpu(), sink, q_pos)
                direct_k_rows.append({"layer": l_idx, "abs_pos": q_pos, "tags": tag_map[q_pos], **mk})

                out_v = torch.matmul(a_b, v_rep_q[:, :t, :])
                mv = _attn_metrics(pr_b, pr_b, out_b.cpu(), out_v.cpu(), sink, q_pos)
                direct_v_rows.append(
                    {
                        "layer": l_idx,
                        "abs_pos": q_pos,
                        "tags": tag_map[q_pos],
                        "attn_jsd": 0.0,
                        "long_range_attn_recall": 1.0,
                        "attn_out_mse": mv["attn_out_mse"],
                    }
                )

    result = {
        "direct_k": direct_k_rows,
        "direct_v": direct_v_rows,
        "long_range_attn_recall_definition": (
            "BF16 high-attention mass retention (top-5% LR overlap); NOT semantic retrieval accuracy"
        ),
        "checkpoints": checkpoints,
    }

    # Propagated path (end-to-end quantized)
    if page_quant_fn is not None:
        prop_rows = []
        prop_cache = PreallocPrefixCache(
            n_layers=n_layers,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            batch_size=1,
            init_capacity=seq_len + 16,
            max_capacity=seq_len + 16,
            dtype=dtype,
            device=device,
        )
        page_counter = 0
        q_prop: dict[int, dict[int, torch.Tensor]] = {l: {} for l in probe_layers}
        for start, end, should_flush in spans:
            need = [p for p in q_positions if start <= p < end]
            hooks = []
            captured = {}
            if need:
                def make_cap(l_idx: int):
                    def h_fn(module, args, kwargs, output):
                        hidden = kwargs.get("hidden_states", args[0] if args else None)
                        pos_emb = kwargs.get("position_embeddings", None)
                        if hidden is None or pos_emb is None:
                            return
                        bsz, t_l, _ = hidden.shape
                        q = module.q_proj(hidden).view(bsz, t_l, n_q, head_dim).transpose(1, 2)
                        k_dummy = module.k_proj(hidden).view(bsz, t_l, n_kv, head_dim).transpose(1, 2)
                        cos, sin = pos_emb
                        q, _ = apply_rotary(q, k_dummy, cos, sin)
                        captured[l_idx] = q.detach()
                    return h_fn

                for l_idx in probe_layers:
                    hooks.append(
                        model.model.layers[l_idx].self_attn.register_forward_hook(
                            make_cap(l_idx), with_kwargs=True
                        )
                    )
            out = model(input_ids=input_ids[:, start:end], past_key_values=prop_cache, use_cache=True)
            del out
            for h in hooks:
                h.remove()
            for l_idx, q_span in captured.items():
                for p in need:
                    q_prop[l_idx][p] = q_span[0, :, p - start, :].float().cpu()
            if should_flush:
                for l_idx in range(n_layers):
                    k_cache, v_cache = get_cache_kv(prop_cache, l_idx)
                    k_hat, v_hat = page_quant_fn(
                        l_idx, page_counter, k_cache[:, :, start:end, :], v_cache[:, :, start:end, :], ref_pack
                    )
                    k_cache[:, :, start:end, :] = k_hat
                    v_cache[:, :, start:end, :] = v_hat
                if post_page_hook is not None:
                    post_page_hook(prop_cache, page_counter, sink, page_size, ref_pack)
                page_counter += 1

        for l_idx in probe_layers:
            k_p, v_p = get_cache_kv(prop_cache, l_idx)
            k_rep_p = k_p[0].repeat_interleave(n_groups, dim=0).float()
            v_rep_p = v_p[0].repeat_interleave(n_groups, dim=0).float()
            k_bf16, v_bf16 = get_cache_kv(bf16_cache, l_idx)
            k_rep_b = k_bf16[0].repeat_interleave(n_groups, dim=0).float()
            v_rep_b = v_bf16[0].repeat_interleave(n_groups, dim=0).float()
            for q_pos in q_positions:
                if q_pos not in q_bank[l_idx] or q_pos not in q_prop[l_idx]:
                    continue
                q_b = q_bank[l_idx][q_pos].to(device).unsqueeze(1)
                q_e = q_prop[l_idx][q_pos].to(device).unsqueeze(1)
                t = q_pos + 1
                sc_b = torch.matmul(q_b, k_rep_b[:, :t, :].transpose(-1, -2)) * scale
                sc_b.masked_fill_(torch.arange(t, device=device).view(1, 1, t) > q_pos, float("-inf"))
                a_b = torch.softmax(sc_b, dim=-1)
                out_b = torch.matmul(a_b, v_rep_b[:, :t, :])
                pr_b = a_b.view(n_kv, n_groups, 1, t).mean(dim=1).squeeze(1).cpu()

                sc_e = torch.matmul(q_e, k_rep_p[:, :t, :].transpose(-1, -2)) * scale
                sc_e.masked_fill_(torch.arange(t, device=device).view(1, 1, t) > q_pos, float("-inf"))
                a_e = torch.softmax(sc_e, dim=-1)
                out_e = torch.matmul(a_e, v_rep_p[:, :t, :])
                pr_e = a_e.view(n_kv, n_groups, 1, t).mean(dim=1).squeeze(1).cpu()
                q_drift = float(torch.mean((q_b - q_e) ** 2).item())
                mp = _attn_metrics(pr_b, pr_e, out_b.cpu(), out_e.cpu(), sink, q_pos)
                prop_rows.append(
                    {
                        "layer": l_idx,
                        "abs_pos": q_pos,
                        "tags": tag_map[q_pos],
                        "q_mse_vs_bf16": q_drift,
                        **mp,
                    }
                )
        result["propagated"] = prop_rows
        del prop_cache

    del bf16_cache
    torch.cuda.empty_cache()
    return result
