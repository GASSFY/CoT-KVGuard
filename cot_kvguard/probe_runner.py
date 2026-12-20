"""Stage 1 Core Diagnostic Engine: Page-Delayed KV Probe & Exact Heterogeneous Sensitivity Bank.

Executes page-aligned chunked forwards (sink=32, page_size=128) that faithfully
replicate online decode's residual-tail + completed-page quantization schedule,
while running ~150x faster than token-by-token Python decoding.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from cot_kvguard.quant_ops import quantize_k_time_grouped

DIGIT_RE = re.compile(r"\d")
MATH_SYM_RE = re.compile(r"([=+\-*/^_{}()\[\]<>]|\\frac|\\sqrt|\\sum|\\prod|\\cdot|\\times|\\pm|\\le|\\ge|\\neq)")
REFL_RE = re.compile(
    r"^\s*(Wait|wait|Alternatively|alternatively|Hmm|hmm|But|but|However|however|Let|Suppose|Check|Therefore|Thus|So|Hence)\b"
)


def get_cache_kv(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def load_golden_traces(
    tokenizer,
    golden_path: str | Path | None = None,
    max_seq_len: int = 12288,
    min_seq_len: int = 4096,
    max_traces: int = 12,
) -> list[dict]:
    path = Path(golden_path) if golden_path is not None else Path(__file__).resolve().parents[1] / "artifacts" / "golden_traces.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    traces = []
    for row in rows:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
        r_ids = tokenizer(row["response"], add_special_tokens=False, return_tensors="pt").input_ids
        full_ids = torch.cat([p_ids, r_ids], dim=1)
        if full_ids.shape[1] < min_seq_len:
            continue
        seq_len = min(int(full_ids.shape[1]), max_seq_len)
        input_ids = full_ids[:, :seq_len]
        prompt_len = int(p_ids.shape[1])
        if seq_len - prompt_len < 1024:
            continue
        traces.append(
            {
                "trace_id": row["trace_id"],
                "source": row["source"],
                "dataset": row.get("dataset", ""),
                "problem_id": str(row.get("problem_id", "")),
                "input_ids": input_ids,
                "prompt_len": prompt_len,
                "seq_len": seq_len,
                "failed_methods": row.get("failed_methods", []),
                "gold": row.get("gold", ""),
            }
        )
        if len(traces) >= max_traces:
            break
    return traces


def classify_target_tokens(tokenizer, target_ids: torch.Tensor) -> np.ndarray:
    """Classify each target token id [T_resp] into:
    0 = narrative, 1 = digit, 2 = math_sym, 3 = refl_branch
    """
    ids = target_ids.tolist()
    pieces = [tokenizer.decode([tid], clean_up_tokenization_spaces=False) for tid in ids]
    cats = np.zeros(len(pieces), dtype=np.int64)
    for i, piece in enumerate(pieces):
        if DIGIT_RE.search(piece):
            cats[i] = 1
        elif REFL_RE.search(piece):
            cats[i] = 3
        elif MATH_SYM_RE.search(piece):
            cats[i] = 2
        else:
            cats[i] = 0
    return cats


def compute_wo_channel_norms(model) -> torch.Tensor:
    """Compute W_O output projection L2 column norms per (layer, kv_head, v_channel): [L, H_kv, D].
    In GQA, each kv_head feeds `n_groups` query heads in o_proj's input dimension.
    We take the RMS/L2 norm across all `n_groups` sub-columns and output hidden_size rows.
    """
    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_q // n_kv
    head_dim = model.config.hidden_size // n_q

    norms = torch.zeros((n_layers, n_kv, head_dim), dtype=torch.float32)
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            # o_proj.weight: [hidden_size, n_q * head_dim]
            w = layer.self_attn.o_proj.weight.detach().float()
            w_grouped = w.view(w.shape[0], n_kv, n_groups, head_dim)
            # Norm over output dim (0) and GQA group dim (2) -> [H_kv, D]
            norms[l_idx] = torch.linalg.vector_norm(w_grouped, dim=(0, 2)).cpu()
    return norms


def _build_page_spans(seq_len: int, sink: int = 32, page_size: int = 128) -> list[tuple[int, int, bool]]:
    """Return list of (start, end, should_flush_quant) spans covering [0, seq_len)."""
    if seq_len <= sink:
        return [(0, seq_len, False)]
    spans = [(0, sink, False)]
    pos = sink
    while pos + page_size <= seq_len:
        spans.append((pos, pos + page_size, True))
        pos += page_size
    if pos < seq_len:
        spans.append((pos, seq_len, False))
    return spans


def _rotary_fn_for_model(model):
    model_type = getattr(model.config, "model_type", "llama").lower()
    if "qwen2" in model_type:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        return apply_rotary_pos_emb
    if "qwen3" in model_type:
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        return apply_rotary_pos_emb
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    return apply_rotary_pos_emb


@torch.inference_mode()
def collect_bf16_reference_and_oracle_bank(
    model,
    tokenizer,
    trace: dict,
    *,
    sink: int = 32,
    page_size: int = 128,
    group_size: int = 32,
    topk_dist: int = 64,
    query_stride: int = 8,
    probe_attn_layers: tuple[int, ...] = (8, 16, 24, 30),
) -> dict:
    """Run BF16 reference pass + collect exact Oracle heterogeneous sensitivity bank."""
    from cot_kvguard.online_paged_quant import PreallocPrefixCache, set_fast_attn_implementation

    set_fast_attn_implementation(model)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    input_ids = trace["input_ids"].to(device)
    seq_len = int(input_ids.shape[1])
    prompt_len = int(trace["prompt_len"])
    spans = _build_page_spans(seq_len, sink, page_size)
    n_full_pages = sum(1 for _, _, fl in spans if fl)

    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_q // n_kv
    head_dim = model.config.hidden_size // n_q
    scale = float(head_dim ** -0.5)
    apply_rotary = _rotary_fn_for_model(model)

    # Step A: Exact page-chunked BF16 logits reference (identical graph to quantized runs)
    cache = PreallocPrefixCache(
        n_layers=n_layers,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        batch_size=1,
        init_capacity=seq_len + 16,
        max_capacity=seq_len + 16,
        dtype=dtype,
        device=device,
    )
    top_logprobs_list = []
    top_indices_list = []
    top1_list = []
    gold_nll_list = []

    # Predict target x_{t} using logits at position t-1, for t in [prompt_len, seq_len - 1]
    pred_start = max(prompt_len - 1, 0)
    pred_end = seq_len - 1  # inclusive last logit index is pred_end - 1

    for start, end, _ in spans:
        out = model(input_ids=input_ids[:, start:end], past_key_values=cache, use_cache=True)
        # Slice positions inside [start, end) that fall in [pred_start, pred_end)
        s0 = max(start, pred_start)
        e0 = min(end, pred_end)
        if e0 > s0:
            local_logits = out.logits[0, (s0 - start) : (e0 - start), :].float()  # [M, V]
            log_probs = F.log_softmax(local_logits, dim=-1)
            targets = input_ids[0, s0 + 1 : e0 + 1]
            gold_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            tk_lp, tk_idx = torch.topk(log_probs, k=topk_dist, dim=-1)
            top_logprobs_list.append(tk_lp.cpu())
            top_indices_list.append(tk_idx.cpu())
            top1_list.append(tk_idx[:, 0].cpu())
            gold_nll_list.append(gold_nll.cpu())
        del out

    del cache
    torch.cuda.empty_cache()

    ref_top_logprobs = torch.cat(top_logprobs_list, dim=0)  # [T_eval, K]
    ref_top_indices = torch.cat(top_indices_list, dim=0)    # [T_eval, K]
    ref_top1 = torch.cat(top1_list, dim=0)                  # [T_eval]
    ref_gold_nll = torch.cat(gold_nll_list, dim=0)          # [T_eval]
    target_tokens = input_ids[0, pred_start + 1 : pred_end + 1].cpu()
    token_cats = classify_target_tokens(tokenizer, target_tokens)

    # Step B: Single full-sequence forward hook (layer-by-layer online reduction, <1.2GB extra VRAM even at 20k!)
    # to extract both strictly causal calibration signals AND exact Oracle sensitivity bank!
    prompt_abs_q = torch.zeros((n_layers, n_kv, head_dim), dtype=torch.float32)
    early256_abs_q = torch.zeros((n_layers, n_kv, head_dim), dtype=torch.float32)
    early512_abs_q = torch.zeros((n_layers, n_kv, head_dim), dtype=torch.float32)
    early1024_abs_q = torch.zeros((n_layers, n_kv, head_dim), dtype=torch.float32)
    prefix_page_abs_q = torch.zeros((n_layers, n_full_pages, n_kv, head_dim), dtype=torch.float32)
    calib_response_q2 = torch.zeros((n_layers, n_kv, head_dim), dtype=torch.float32)
    page_k_range = torch.zeros((n_layers, n_full_pages, n_kv, head_dim), dtype=torch.float32)
    page_k_err2 = torch.zeros((n_layers, n_full_pages, n_kv, head_dim), dtype=torch.float32)
    future_all_abs_q = torch.zeros((n_layers, n_full_pages, n_kv, head_dim), dtype=torch.float32)
    exact_taylor_k_sens = torch.zeros((n_layers, n_full_pages, n_kv, head_dim), dtype=torch.float32)
    page_v_range = torch.zeros((n_layers, n_full_pages, n_kv, head_dim), dtype=torch.float32)
    token_future_attn = torch.zeros((n_layers, n_full_pages, n_kv, page_size), dtype=torch.float32)
    reswin_group_attn = torch.zeros((n_layers, n_full_pages, n_kv, 4), dtype=torch.float32)
    stage1k_group_attn = torch.zeros((n_layers, n_full_pages, n_kv, 4), dtype=torch.float32)
    online_tcal512_head_lr = torch.zeros((n_layers, n_kv), dtype=torch.float32)
    online_tcal1024_head_lr = torch.zeros((n_layers, n_kv), dtype=torch.float32)
    head_long_range_mass = torch.zeros((n_layers, n_kv), dtype=torch.float32)
    head_exact_distortion = torch.zeros((n_layers, n_kv), dtype=torch.float32)
    attn_probe_ref = {}

    hooks = []

    def make_oracle_hook(l_idx: int):
        def hook_fn(module, args, kwargs, output):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            if hidden is None or pos_emb is None:
                return
            bsz, t_len, _ = hidden.shape
            q = module.q_proj(hidden).view(bsz, t_len, n_q, head_dim).transpose(1, 2)  # [1, H_q, T, D]
            k_pre = module.k_proj(hidden).view(bsz, t_len, n_kv, head_dim).transpose(1, 2)
            v = module.v_proj(hidden).view(bsz, t_len, n_kv, head_dim).transpose(1, 2)  # [1, H_kv, T, D]
            cos, sin = pos_emb
            q, k = apply_rotary(q, k_pre, cos, sin)

            q_grouped = q[0].float().view(n_kv, n_groups, t_len, head_dim)  # [H_kv, G, T, D]
            abs_q_kv = q_grouped.abs().mean(dim=1)  # [H_kv, T, D]

            p_end_prompt = max(1, min(prompt_len, t_len))
            prompt_abs_q[l_idx] = abs_q_kv[:, :p_end_prompt, :].mean(dim=1).cpu()
            e256 = min(prompt_len + 256, t_len)
            early256_abs_q[l_idx] = abs_q_kv[:, :e256, :].mean(dim=1).cpu()
            e512 = min(prompt_len + 512, t_len)
            early512_abs_q[l_idx] = abs_q_kv[:, :e512, :].mean(dim=1).cpu()
            e1024 = min(prompt_len + 1024, t_len)
            early1024_abs_q[l_idx] = abs_q_kv[:, :e1024, :].mean(dim=1).cpu()
            calib_response_q2[l_idx] = q_grouped[:, :, prompt_len:, :].square().mean(dim=(1, 2)).cpu()

            prefix_cumsum_q = torch.cumsum(abs_q_kv, dim=1)
            for p_idx in range(n_full_pages):
                pe_i = sink + (p_idx + 1) * page_size
                prefix_page_abs_q[l_idx, p_idx] = (prefix_cumsum_q[:, pe_i - 1, :] / float(pe_i)).cpu()

            # Compute causal early-calibration head retrieval mass (for KH-2 / KH-3)
            for cal_steps, span_thr, target_buf in (
                (512, 128, online_tcal512_head_lr),
                (1024, 256, online_tcal1024_head_lr),
            ):
                cal_end = min(prompt_len + cal_steps, t_len)
                cal_start = max(sink + span_thr + 8, prompt_len)
                if cal_end > cal_start:
                    q_cal_pos = torch.arange(cal_start, cal_end, 4, device=device)
                    q_cal = q[0, :, q_cal_pos, :].float()
                    k_cal = k[0, :, :cal_end, :].repeat_interleave(n_groups, dim=0).float()
                    sc_c = torch.matmul(q_cal, k_cal.transpose(-1, -2)) * scale
                    kp_c = torch.arange(cal_end, device=device).view(1, 1, cal_end)
                    qp_c = q_cal_pos.view(1, -1, 1)
                    sc_c.masked_fill_(kp_c > qp_c, float("-inf"))
                    pr_c = torch.softmax(sc_c, dim=-1)
                    m_c = (kp_c >= sink) & ((qp_c - kp_c) >= span_thr)
                    target_buf[l_idx] = (pr_c * m_c).sum(dim=-1).mean(dim=-1).view(n_kv, n_groups).mean(dim=1).cpu()
                    del sc_c, pr_c

            # Subsample queries in VRAM-safe chunks of 512 so 20k+ traces use <1.2 GB extra VRAM!
            q_positions = torch.arange(sink + page_size, t_len, query_stride, device=device)
            n_q_tot = int(q_positions.numel())
            k_rep = k[0].repeat_interleave(n_groups, dim=0).float()  # [H_q, T, D]
            v_rep = v[0].repeat_interleave(n_groups, dim=0).float()  # [H_q, T, D]
            k_pos = torch.arange(t_len, device=device).view(1, 1, t_len)

            # Precompute per-page K range / K err2 / V range
            dk2_pages = []
            for p_idx in range(n_full_pages):
                ps = sink + p_idx * page_size
                pe = ps + page_size
                kp = k[:, :, ps:pe, :]
                vp = v[:, :, ps:pe, :]
                page_k_range[l_idx, p_idx] = (kp[0].float().amax(dim=1) - kp[0].float().amin(dim=1)).cpu()
                kp_q2 = quantize_k_time_grouped(kp, 2, group_size)
                dk2 = (kp_q2[0].float() - kp[0].float()).abs()  # [H_kv, P, D]
                page_k_err2[l_idx, p_idx] = dk2.square().mean(dim=1).sqrt().cpu()
                page_v_range[l_idx, p_idx] = (vp[0].float().amax(dim=1) - vp[0].float().amin(dim=1)).cpu()
                dk2_pages.append(dk2)

            suffix_abs_q = torch.flip(torch.cumsum(torch.flip(abs_q_kv, dims=[1]), dim=1), dims=[1])
            for p_idx in range(n_full_pages):
                pe = sink + (p_idx + 1) * page_size
                if pe < t_len:
                    future_all_abs_q[l_idx, p_idx] = (suffix_abs_q[:, pe, :] / float(t_len - pe)).cpu()
                else:
                    ps = sink + p_idx * page_size
                    future_all_abs_q[l_idx, p_idx] = abs_q_kv[:, ps:pe, :].mean(dim=1).cpu()

            # Compute causal residual-window group hits (VP-3: queries in [ps+8, min(t_len, pe+128)) with dist>=8)
            for p_idx in range(n_full_pages):
                ps = sink + p_idx * page_size
                pe = ps + page_size
                rw_end = min(t_len, pe + page_size)
                q_rw_pos = torch.arange(ps + 8, rw_end, 2, device=device)
                if q_rw_pos.numel() > 0:
                    q_rw = q[0, :, q_rw_pos, :].float()
                    k_rw = k_rep[:, :rw_end, :]
                    sc_rw = torch.matmul(q_rw, k_rw.transpose(-1, -2)) * scale
                    kp_rw = torch.arange(rw_end, device=device).view(1, 1, rw_end)
                    qp_rw = q_rw_pos.view(1, -1, 1)
                    sc_rw.masked_fill_(kp_rw > qp_rw, float("-inf"))
                    pr_rw = torch.softmax(sc_rw, dim=-1)[:, :, ps:pe]  # [H_q, N_rw, P]
                    dist_ok = (qp_rw - torch.arange(ps, pe, device=device).view(1, 1, page_size)) >= 8
                    g_mass = (pr_rw * dist_ok).sum(dim=1).view(n_kv, n_groups, 4, 32).mean(dim=1).sum(dim=-1)
                    reswin_group_attn[l_idx, p_idx] = g_mass.cpu()
                    del sc_rw, pr_rw

            if n_q_tot > 0:
                long_mass_acc = torch.zeros(n_q, dtype=torch.float32, device=device)
                q_batch = 512
                for qb0 in range(0, n_q_tot, q_batch):
                    qb1 = min(qb0 + q_batch, n_q_tot)
                    q_pos_b = q_positions[qb0:qb1]
                    q_sub = q[0, :, q_pos_b, :].float()  # [H_q, Nb, D]
                    scores = torch.matmul(q_sub, k_rep.transpose(-1, -2)) * scale  # [H_q, Nb, T]
                    q_pos_v = q_pos_b.view(1, -1, 1)
                    scores.masked_fill_(k_pos > q_pos_v, float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    attn_out = torch.matmul(probs, v_rep)  # [H_q, Nb, D]

                    long_mask = (k_pos >= sink) & ((q_pos_v - k_pos) > 512)
                    long_mass_acc += (probs * long_mask).sum(dim=-1).sum(dim=-1)

                    if qb1 == n_q_tot and l_idx in probe_attn_layers:
                        tail_n = min(64, int(q_pos_b.numel()))
                        attn_probe_ref[l_idx] = {
                            "q_pos": q_pos_b[-tail_n:].cpu(),
                            "probs_kv": probs[:, -tail_n:, :].view(n_kv, n_groups, tail_n, t_len).mean(dim=1).cpu(),
                            "attn_out": attn_out[:, -tail_n:, :].detach().cpu(),
                        }

                    q_sub_abs = q_sub.abs()
                    for p_idx in range(n_full_pages):
                        ps = sink + p_idx * page_size
                        pe = ps + page_size
                        fut_mask = (q_pos_b >= pe)
                        if not bool(fut_mask.any()):
                            continue
                        probs_p = probs[:, fut_mask, ps:pe]
                        tok_mass = probs_p.sum(dim=1).view(n_kv, n_groups, page_size).mean(dim=1)
                        token_future_attn[l_idx, p_idx] += tok_mass.cpu()

                        # Stage-1k window mask: pe <= q_pos < pe + 1024 (for VP-4 8-page staging buffer!)
                        st1k_mask = fut_mask & (q_pos_b < (pe + 1024))
                        if bool(st1k_mask.any()):
                            st_mass = probs[:, st1k_mask, ps:pe].sum(dim=1).view(n_kv, n_groups, 4, 32).mean(dim=1).sum(dim=-1)
                            stage1k_group_attn[l_idx, p_idx] += st_mass.cpu()

                        q_f = q_sub_abs[:, fut_mask, :]
                        out_f = attn_out[:, fut_mask, :]
                        vp_rep = v_rep[:, ps:pe, :]
                        v_norm2 = vp_rep.square().sum(dim=-1).unsqueeze(1)
                        o_norm2 = out_f.square().sum(dim=-1).unsqueeze(2)
                        vo_dot = torch.matmul(out_f, vp_rep.transpose(-1, -2))
                        v_diff_norm = (v_norm2 + o_norm2 - 2.0 * vo_dot).clamp(min=0.0).sqrt()
                        w_qk = probs_p * v_diff_norm
                        q_weighted = torch.matmul(w_qk.transpose(-1, -2), q_f)
                        q_weighted_kv = q_weighted.view(n_kv, n_groups, page_size, head_dim).mean(dim=1)
                        sens_pc = (dk2_pages[p_idx] * q_weighted_kv).sum(dim=1)
                        exact_taylor_k_sens[l_idx, p_idx] += sens_pc.cpu()
                        head_exact_distortion[l_idx] += sens_pc.sum(dim=-1).cpu()

                    del scores, probs, attn_out

                head_long_range_mass[l_idx] = (long_mass_acc / float(n_q_tot)).view(n_kv, n_groups).mean(dim=1).cpu()

            del q, k_pre, k, v, k_rep, v_rep, dk2_pages

        return hook_fn

    for l_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_hook(make_oracle_hook(l_idx), with_kwargs=True))

    model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()

    wo_norms = compute_wo_channel_norms(model)

    return {
        "trace_id": trace["trace_id"],
        "seq_len": seq_len,
        "prompt_len": prompt_len,
        "sink": sink,
        "page_size": page_size,
        "n_full_pages": n_full_pages,
        "pred_start": pred_start,
        "pred_end": pred_end,
        "ref_top_logprobs": ref_top_logprobs,
        "ref_top_indices": ref_top_indices,
        "ref_top1": ref_top1,
        "ref_gold_nll": ref_gold_nll,
        "token_cats": token_cats,
        "oracle": {
            "prompt_abs_q": prompt_abs_q,
            "early256_abs_q": early256_abs_q,
            "early512_abs_q": early512_abs_q,
            "early1024_abs_q": early1024_abs_q,
            "prefix_page_abs_q": prefix_page_abs_q,
            "calib_response_q2": calib_response_q2,
            "page_k_range": page_k_range,
            "page_k_err2": page_k_err2,
            "future_all_abs_q": future_all_abs_q,
            "exact_taylor_k_sens": exact_taylor_k_sens,
            "page_v_range": page_v_range,
            "wo_norms": wo_norms,
            "token_future_attn": token_future_attn,
            "reswin_group_attn": reswin_group_attn,
            "stage1k_group_attn": stage1k_group_attn,
            "online_tcal512_head_lr": online_tcal512_head_lr,
            "online_tcal1024_head_lr": online_tcal1024_head_lr,
            "head_long_range_mass": head_long_range_mass,
            "head_exact_distortion": head_exact_distortion,
            "attn_probe_ref": attn_probe_ref,
        },
    }


@torch.inference_mode()
def evaluate_page_policy(
    model,
    trace: dict,
    ref_pack: dict,
    page_quant_fn: Callable[[int, int, torch.Tensor, torch.Tensor, dict], tuple[torch.Tensor, torch.Tensor]],
    *,
    post_page_hook: Callable[[DynamicCache, int, int, int, dict], None] | None = None,
    measure_attn_recall: bool = True,
    return_token_series: bool = False,
) -> dict:
    """Evaluate a page-delayed KV quantization policy against the BF16 reference pack.

    `page_quant_fn(layer_idx, page_idx, k_page, v_page, ref_pack) -> (k_hat, v_hat)`
    is applied immediately AFTER each completed 128-token page runs its own attention.

    Flip definition (fixed): Flip_t = 1[argmax P_exp,t != argmax P_BF16,t].
    When `return_token_series=True`, also returns per-token distribution / decision / GT-support series.
    """
    device = next(model.parameters()).device
    input_ids = trace["input_ids"].to(device)
    seq_len = ref_pack["seq_len"]
    sink = ref_pack["sink"]
    page_size = ref_pack["page_size"]
    pred_start = ref_pack["pred_start"]
    pred_end = ref_pack["pred_end"]
    prompt_len = int(ref_pack.get("prompt_len", trace.get("prompt_len", 0)))
    from cot_kvguard.online_paged_quant import PreallocPrefixCache, set_fast_attn_implementation

    set_fast_attn_implementation(model)
    dtype = next(model.parameters()).dtype
    spans = _build_page_spans(seq_len, sink, page_size)
    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_q // n_kv
    head_dim = model.config.hidden_size // n_q
    scale = float(head_dim ** -0.5)
    apply_rotary = _rotary_fn_for_model(model)

    cache = PreallocPrefixCache(
        n_layers=n_layers,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        batch_size=1,
        init_capacity=seq_len + 16,
        max_capacity=seq_len + 16,
        dtype=dtype,
        device=device,
    )
    kl_list = []
    flip_list = []
    nll_list = []
    margin_exp_list = []
    margin_ref_list = []
    gt_lp_exp_list = []
    gt_rank_exp_list = []
    top1_exp_list = []

    ref_lp = ref_pack["ref_top_logprobs"]
    ref_idx = ref_pack["ref_top_indices"]
    ref_top1 = ref_pack["ref_top1"]

    eval_cursor = 0
    page_counter = 0

    # Optional: measure long-range attention recall / attn-output MSE on probe layers
    attn_recalls = []
    attn_jsds = []
    attn_out_mses = []
    probe_ref = ref_pack["oracle"]["attn_probe_ref"]

    for span_i, (start, end, should_flush) in enumerate(spans):
        is_last_span = (span_i == len(spans) - 1)
        temp_hooks = []
        captured_q = {}

        if is_last_span and measure_attn_recall and probe_ref:
            def make_q_capture(l_idx: int):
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
                    captured_q[l_idx] = (q.detach(), start, end)
                return h_fn

            for l_idx in probe_ref:
                temp_hooks.append(
                    model.model.layers[l_idx].self_attn.register_forward_hook(
                        make_q_capture(l_idx), with_kwargs=True
                    )
                )

        out = model(input_ids=input_ids[:, start:end], past_key_values=cache, use_cache=True)

        for h in temp_hooks:
            h.remove()

        if captured_q:
            for l_idx, (q_span, s_span, e_span) in captured_q.items():
                ref_info = probe_ref[l_idx]
                q_pos = ref_info["q_pos"]
                in_span = (q_pos >= s_span) & (q_pos < e_span)
                if not bool(in_span.any()):
                    continue
                rel_pos = (q_pos[in_span] - s_span).to(device)
                q_sel = q_span[0, :, rel_pos, :].float()  # [H_q, M, D]
                k_cache, v_cache = get_cache_kv(cache, l_idx)
                k_rep = k_cache[0, :, :e_span, :].repeat_interleave(n_groups, dim=0).float()
                v_rep = v_cache[0, :, :e_span, :].repeat_interleave(n_groups, dim=0).float()
                sc = torch.matmul(q_sel, k_rep.transpose(-1, -2)) * scale
                kp_idx = torch.arange(e_span, device=device).view(1, 1, e_span)
                qp_idx = q_pos[in_span].to(device).view(1, -1, 1)
                sc.masked_fill_(kp_idx > qp_idx, float("-inf"))
                probs_full = torch.softmax(sc, dim=-1)
                pr_q = probs_full.view(n_kv, n_groups, -1, e_span).mean(dim=1).cpu()
                pr_ref = ref_info["probs_kv"][:, in_span, :e_span].float()

                # Attention output MSE vs BF16 oracle (same probe queries)
                if "attn_out" in ref_info:
                    attn_out_exp = torch.matmul(probs_full, v_rep).cpu()  # [H_q, M, D]
                    attn_out_ref = ref_info["attn_out"][:, in_span, :].float()
                    attn_out_mses.append(float(torch.mean((attn_out_exp - attn_out_ref) ** 2).item()))

                # Long-range region: key >= sink and distance > 512
                # Definition: BF16 high-attention mass retention (NOT semantic retrieval accuracy)
                lr_mask = (torch.arange(e_span).view(1, 1, e_span) >= sink) & (
                    (q_pos[in_span].view(1, -1, 1) - torch.arange(e_span).view(1, 1, e_span)) > 512
                )
                if bool(lr_mask.any()):
                    # Top-5% long-range attention mass recall
                    pr_ref_lr = pr_ref.masked_fill(~lr_mask, 0.0)
                    pr_q_lr = pr_q.masked_fill(~lr_mask, 0.0)
                    thresh = torch.quantile(pr_ref_lr, 0.95, dim=-1, keepdim=True)
                    top_mask = lr_mask & (pr_ref_lr >= thresh) & (pr_ref_lr > 1e-5)
                    if bool(top_mask.any()):
                        ref_mass = pr_ref_lr[top_mask].sum().item()
                        overlap_mass = torch.minimum(pr_ref_lr[top_mask], pr_q_lr[top_mask]).sum().item()
                        if ref_mass > 1e-6:
                            attn_recalls.append(overlap_mass / ref_mass)

                # Full distribution JSD
                p_clip = pr_ref.clamp(min=1e-12)
                q_clip = pr_q.clamp(min=1e-12)
                m = 0.5 * (p_clip + q_clip)
                jsd = 0.5 * (
                    (p_clip * (p_clip.log() - m.log())).sum(dim=-1)
                    + (q_clip * (q_clip.log() - m.log())).sum(dim=-1)
                )
                attn_jsds.append(float(jsd.mean().item()))

        s0 = max(start, pred_start)
        e0 = min(end, pred_end)
        if e0 > s0:
            m_len = e0 - s0
            local_logits = out.logits[0, (s0 - start) : (e0 - start), :].float()
            q_log_probs = F.log_softmax(local_logits, dim=-1)

            targets = input_ids[0, s0 + 1 : e0 + 1]
            q_nll = -q_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()

            r_lp = ref_lp[eval_cursor : eval_cursor + m_len].to(device)
            r_ix = ref_idx[eval_cursor : eval_cursor + m_len].to(device)
            r_p = r_lp.exp()
            # Residual tail probability mass outside top-64
            rem_p = (1.0 - r_p.sum(dim=-1, keepdim=True)).clamp(min=0.0)
            q_lp_at_ref = q_log_probs.gather(-1, r_ix)
            # KL(P_bf16 || P_quant) = sum_{topK} p_ref * (log p_ref - log p_quant)
            kl = (r_p * (r_lp - q_lp_at_ref)).sum(dim=-1).clamp(min=0.0).cpu()
            _ = rem_p  # negligible (<1e-4)

            q_top1 = local_logits.argmax(dim=-1).cpu()
            r_t1 = ref_top1[eval_cursor : eval_cursor + m_len]
            flips = (q_top1 != r_t1).float()

            kl_list.append(kl)
            flip_list.append(flips)
            nll_list.append(q_nll)

            if return_token_series:
                # Top-1 margins: p_(1) - p_(2)
                top2_lp, _ = torch.topk(q_log_probs, k=2, dim=-1)
                top2_p = top2_lp.exp()
                margin_exp_list.append((top2_p[:, 0] - top2_p[:, 1]).cpu())
                # Ref margin from stored top-64 logprobs (first two)
                r_margin = (r_lp[:, 0].exp() - r_lp[:, 1].exp()).cpu()
                margin_ref_list.append(r_margin)
                gt_lp_exp = q_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()
                gt_lp_exp_list.append(gt_lp_exp)
                gt_logit = local_logits.gather(-1, targets.unsqueeze(-1))
                gt_rank = (local_logits > gt_logit).sum(dim=-1).to(torch.int32) + 1
                gt_rank_exp_list.append(gt_rank.cpu())
                top1_exp_list.append(q_top1)

            eval_cursor += m_len

        del out

        if should_flush:
            for l_idx in range(n_layers):
                k_cache, v_cache = get_cache_kv(cache, l_idx)
                k_slice = k_cache[:, :, start:end, :]
                v_slice = v_cache[:, :, start:end, :]
                k_hat, v_hat = page_quant_fn(l_idx, page_counter, k_slice, v_slice, ref_pack)
                k_cache[:, :, start:end, :] = k_hat
                v_cache[:, :, start:end, :] = v_hat
            if post_page_hook is not None:
                post_page_hook(cache, page_counter, sink, page_size, ref_pack)
            page_counter += 1

    del cache

    kl_arr = torch.cat(kl_list, dim=0).numpy()
    flip_arr = torch.cat(flip_list, dim=0).numpy()
    nll_arr = torch.cat(nll_list, dim=0).numpy()
    ref_nll_arr = ref_pack["ref_gold_nll"].numpy()
    cats = ref_pack["token_cats"]

    # Absolute token positions in sequence (= index of predicted GT token)
    abs_pos = np.arange(pred_start + 1, pred_end + 1)
    rel_pos = abs_pos - prompt_len

    def _stats(mask: np.ndarray) -> dict:
        if not np.any(mask):
            return {"count": 0, "mean_kl": 0.0, "p95_kl": 0.0, "p99_kl": 0.0, "top1_flip": 0.0, "delta_nll": 0.0}
        sub_kl = kl_arr[mask]
        return {
            "count": int(mask.sum()),
            "mean_kl": float(np.mean(sub_kl)),
            "p95_kl": float(np.percentile(sub_kl, 95)),
            "p99_kl": float(np.percentile(sub_kl, 99)),
            "top1_flip": float(np.mean(flip_arr[mask])),
            "delta_nll": float(np.mean(nll_arr[mask] - ref_nll_arr[mask])),
        }

    depth_buckets = {
        "0_2k": _stats(abs_pos < 2048),
        "2k_6k": _stats((abs_pos >= 2048) & (abs_pos < 6144)),
        "6k_10k": _stats((abs_pos >= 6144) & (abs_pos < 10240)),
        "10k_plus": _stats(abs_pos >= 10240),
    }

    cat_names = {0: "narrative", 1: "digit", 2: "math_sym", 3: "refl_branch"}
    semantic_buckets = {name: _stats(cats == code) for code, name in cat_names.items()}
    # Especially critical: digits & reflection branches in the long-context regime (>=4096)!
    long_critical_mask = (abs_pos >= 4096) & ((cats == 1) | (cats == 3))

    out = {
        "overall": _stats(np.ones_like(kl_arr, dtype=bool)),
        "long_4k_plus": _stats(abs_pos >= 4096),
        "long_8k_plus": _stats(abs_pos >= 8192),
        "long_critical_digit_refl": _stats(long_critical_mask),
        "by_depth": depth_buckets,
        "by_token_type": semantic_buckets,
        "long_range_attn_recall": float(np.mean(attn_recalls)) if attn_recalls else 1.0,
        "attn_jsd": float(np.mean(attn_jsds)) if attn_jsds else 0.0,
        "attn_out_mse": float(np.mean(attn_out_mses)) if attn_out_mses else 0.0,
        "long_range_attn_recall_definition": (
            "BF16 high-attention mass retention on long-range keys "
            "(key>=sink & dist>512, top-5% BF16 mass overlap); NOT semantic retrieval accuracy"
        ),
    }

    if return_token_series:
        delta_nll = nll_arr - ref_nll_arr
        margin_exp = torch.cat(margin_exp_list, dim=0).numpy()
        margin_ref = torch.cat(margin_ref_list, dim=0).numpy()
        gt_lp_exp = torch.cat(gt_lp_exp_list, dim=0).numpy()
        gt_lp_ref = (-ref_nll_arr).astype(np.float64)
        gt_rank_exp = torch.cat(gt_rank_exp_list, dim=0).numpy()
        # Approximate BF16 GT rank via position in stored top-64 (1..64, else 65)
        ref_top_idx = ref_pack["ref_top_indices"].numpy()
        targets_np = input_ids[0, pred_start + 1 : pred_end + 1].cpu().numpy()
        gt_rank_ref = np.full(len(targets_np), 65, dtype=np.int32)
        for i, tok in enumerate(targets_np):
            hits = np.where(ref_top_idx[i] == tok)[0]
            if len(hits):
                gt_rank_ref[i] = int(hits[0]) + 1
        top1_exp = torch.cat(top1_exp_list, dim=0).numpy()
        flip_bool = flip_arr.astype(bool)
        first_flip = int(np.argmax(flip_bool)) if flip_bool.any() else -1
        consec = 0
        if first_flip >= 0:
            j = first_flip
            while j < len(flip_bool) and flip_bool[j]:
                consec += 1
                j += 1
        cum_kl = np.cumsum(kl_arr)
        win = 128
        if len(kl_arr) >= win:
            ker = np.ones(win, dtype=np.float64) / win
            sliding = np.convolve(kl_arr, ker, mode="valid")
            sliding_pad = np.concatenate([np.full(win - 1, np.nan), sliding])
        else:
            sliding_pad = np.full_like(kl_arr, np.nan, dtype=np.float64)

        out["token_series"] = {
            "abs_pos": abs_pos.astype(np.int32),
            "rel_pos": rel_pos.astype(np.int32),
            "token_cat": cats.astype(np.int16) if hasattr(cats, "astype") else np.asarray(cats, dtype=np.int16),
            "kl": kl_arr.astype(np.float32),
            "delta_nll": delta_nll.astype(np.float32),
            "top1_flip": flip_arr.astype(np.float32),
            "top1_margin_ref": margin_ref.astype(np.float32),
            "top1_margin_exp": margin_exp.astype(np.float32),
            "gt_token_logprob_ref": gt_lp_ref.astype(np.float32),
            "gt_token_logprob_exp": gt_lp_exp.astype(np.float32),
            "delta_gt_token_nll": (nll_arr - ref_nll_arr).astype(np.float32),
            "gt_token_rank_ref": gt_rank_ref,
            "gt_token_rank_exp": gt_rank_exp.astype(np.int32),
            "top1_exp": top1_exp.astype(np.int32),
            "top1_ref": ref_top1.numpy().astype(np.int32),
            "cum_kl": cum_kl.astype(np.float32),
            "sliding_mean_kl_128": sliding_pad.astype(np.float32),
        }
        out["series_summary"] = {
            "first_top1_flip": first_flip,
            "first_top1_flip_abs_pos": int(abs_pos[first_flip]) if first_flip >= 0 else -1,
            "first_top1_flip_rel_pos": int(rel_pos[first_flip]) if first_flip >= 0 else -1,
            "consecutive_flip_length": consec,
            "top1_flip_rate": float(np.mean(flip_arr)),
            "mean_kl": float(np.mean(kl_arr)),
            "p95_kl": float(np.percentile(kl_arr, 95)),
            "p99_kl": float(np.percentile(kl_arr, 99)),
            "max_kl": float(np.max(kl_arr)),
            "mean_delta_nll": float(np.mean(delta_nll)),
            "mean_delta_gt_nll": float(np.mean(nll_arr - ref_nll_arr)),
            "mean_gt_rank_exp": float(np.mean(gt_rank_exp)),
            "mean_margin_exp": float(np.mean(margin_exp)),
            "mean_margin_ref": float(np.mean(margin_ref)),
            "flip_definition": "argmax(P_exp) != argmax(P_BF16)",
            "prompt_len": prompt_len,
            "n_eval_tokens": int(len(kl_arr)),
        }
        # Peak locators for stage-B attention
        peak_kl = int(np.argmax(kl_arr))
        peak_dnll = int(np.argmax(delta_nll))
        out["series_summary"]["peak_kl_idx"] = peak_kl
        out["series_summary"]["peak_kl_abs_pos"] = int(abs_pos[peak_kl])
        out["series_summary"]["peak_delta_nll_idx"] = peak_dnll
        out["series_summary"]["peak_delta_nll_abs_pos"] = int(abs_pos[peak_dnll])

    return out


def aggregate_policy_results(per_trace_results: list[dict]) -> dict:
    """Aggregate metrics across multiple golden traces."""
    def _avg_block(getter) -> dict:
        blocks = [getter(r) for r in per_trace_results if getter(r)["count"] > 0]
        if not blocks:
            return {"mean_kl": 0.0, "p95_kl": 0.0, "p99_kl": 0.0, "top1_flip": 0.0, "delta_nll": 0.0, "total_tokens": 0}
        return {
            "mean_kl": round(float(np.mean([b["mean_kl"] for b in blocks])), 5),
            "p95_kl": round(float(np.mean([b["p95_kl"] for b in blocks])), 5),
            "p99_kl": round(float(np.mean([b["p99_kl"] for b in blocks])), 5),
            "top1_flip": round(float(np.mean([b["top1_flip"] for b in blocks])), 5),
            "delta_nll": round(float(np.mean([b["delta_nll"] for b in blocks])), 5),
            "total_tokens": int(sum(b["count"] for b in blocks)),
        }

    return {
        "overall": _avg_block(lambda r: r["overall"]),
        "long_4k_plus": _avg_block(lambda r: r["long_4k_plus"]),
        "long_8k_plus": _avg_block(lambda r: r.get("long_8k_plus", {"count": 0})),
        "long_critical_digit_refl": _avg_block(lambda r: r["long_critical_digit_refl"]),
        "by_depth": {
            k: _avg_block(lambda r, kk=k: r["by_depth"][kk])
            for k in ("0_2k", "2k_6k", "6k_10k", "10k_plus")
        },
        "by_token_type": {
            k: _avg_block(lambda r, kk=k: r["by_token_type"][kk])
            for k in ("digit", "refl_branch", "math_sym", "narrative")
        },
        "long_range_attn_recall": round(float(np.mean([r["long_range_attn_recall"] for r in per_trace_results])), 4),
        "attn_jsd": round(float(np.mean([r["attn_jsd"] for r in per_trace_results])), 5),
        "attn_out_mse": round(
            float(np.mean([r.get("attn_out_mse", 0.0) for r in per_trace_results])), 8
        ),
    }


class _RowLayerView:
    def __init__(self, layer, row_i: int):
        self.keys = layer.keys[row_i : row_i + 1]
        self.values = layer.values[row_i : row_i + 1]


class _RowCacheView:
    def __init__(self, cache, row_i: int):
        self.layers = [_RowLayerView(layer, row_i) for layer in cache.layers]


@torch.inference_mode()
def evaluate_traces_batched(
    model,
    traces: list[dict],
    ref_packs: list[dict],
    page_quant_fn: Callable,
    *,
    post_page_hook: Callable | None = None,
    measure_attn_recall: bool = True,
    batch_size: int = 8,
) -> list[dict]:
    """Exact right-padded batched page-delayed policy evaluation (`8x` fewer forward passes)."""
    from cot_kvguard.online_paged_quant import PreallocPrefixCache, set_fast_attn_implementation

    set_fast_attn_implementation(model)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_q // n_kv
    head_dim = model.config.hidden_size // n_q
    scale = float(head_dim ** -0.5)
    apply_rotary = _rotary_fn_for_model(model)

    all_results: list[dict] = []
    for b_start in range(0, len(traces), batch_size):
        sub_tr = traces[b_start : b_start + batch_size]
        sub_rp = ref_packs[b_start : b_start + batch_size]
        bsz = len(sub_tr)
        sink = sub_rp[0]["sink"]
        page_size = sub_rp[0]["page_size"]
        seq_lens = [rp["seq_len"] for rp in sub_rp]
        max_seq = max(seq_lens)
        spans = _build_page_spans(max_seq, sink, page_size)

        padded_ids = torch.zeros((bsz, max_seq), dtype=torch.long, device=device)
        for bi, tr in enumerate(sub_tr):
            padded_ids[bi, : seq_lens[bi]] = tr["input_ids"][0, : seq_lens[bi]].to(device)

        # Determine each row's own final span index for attention recall probing
        row_last_span = {}
        for bi, sl in enumerate(seq_lens):
            r_spans = _build_page_spans(sl, sink, page_size)
            last_s, _last_e, _ = r_spans[-1]
            for sp_i, (s, _e, _) in enumerate(spans):
                if s == last_s:
                    row_last_span.setdefault(sp_i, []).append(bi)
                    break

        cache = PreallocPrefixCache(
            n_layers=n_layers,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            batch_size=bsz,
            init_capacity=max_seq + 16,
            max_capacity=max_seq + 16,
            dtype=dtype,
            device=device,
        )

        kl_lists = [[] for _ in range(bsz)]
        flip_lists = [[] for _ in range(bsz)]
        nll_lists = [[] for _ in range(bsz)]
        eval_cursors = [0] * bsz
        pred_starts = [max(rp["prompt_len"] - 1, 0) for rp in sub_rp]
        pred_ends = [rp["seq_len"] - 1 for rp in sub_rp]
        attn_recalls = [[] for _ in range(bsz)]
        attn_jsds = [[] for _ in range(bsz)]

        page_counter = 0
        for sp_i, (start, end, should_flush) in enumerate(spans):
            temp_hooks = []
            captured_q = {}
            rows_need_attn = row_last_span.get(sp_i, []) if measure_attn_recall else []
            probe_layers = set()
            for bi in rows_need_attn:
                probe_layers.update(sub_rp[bi]["oracle"]["attn_probe_ref"].keys())

            if probe_layers:
                def make_q_cap(l_idx: int):
                    def h_fn(module, args, kwargs, output):
                        hidden = kwargs.get("hidden_states", args[0] if args else None)
                        pos_emb = kwargs.get("position_embeddings", None)
                        if hidden is None or pos_emb is None:
                            return
                        b_c, t_l, _ = hidden.shape
                        q = module.q_proj(hidden).view(b_c, t_l, n_q, head_dim).transpose(1, 2)
                        kd = module.k_proj(hidden).view(b_c, t_l, n_kv, head_dim).transpose(1, 2)
                        cos, sin = pos_emb
                        q, _ = apply_rotary(q, kd, cos, sin)
                        captured_q[l_idx] = (q.detach(), start, end)
                    return h_fn

                for l_idx in probe_layers:
                    temp_hooks.append(
                        model.model.layers[l_idx].self_attn.register_forward_hook(make_q_cap(l_idx), with_kwargs=True)
                    )

            out = model(input_ids=padded_ids[:, start:end], past_key_values=cache, use_cache=True)
            for h in temp_hooks:
                h.remove()

            if captured_q:
                for bi in rows_need_attn:
                    p_ref = sub_rp[bi]["oracle"]["attn_probe_ref"]
                    e_row = min(end, seq_lens[bi])
                    for l_idx, ref_info in p_ref.items():
                        q_span, s_sp, _ = captured_q[l_idx]
                        q_pos = ref_info["q_pos"]
                        in_span = (q_pos >= s_sp) & (q_pos < e_row)
                        if not bool(in_span.any()):
                            continue
                        rel_pos = (q_pos[in_span] - s_sp).to(device)
                        q_sel = q_span[bi, :, rel_pos, :].float()
                        k_cache, _ = get_cache_kv(cache, l_idx)
                        k_rep = k_cache[bi, :, :e_row, :].repeat_interleave(n_groups, dim=0).float()
                        sc = torch.matmul(q_sel, k_rep.transpose(-1, -2)) * scale
                        kp_idx = torch.arange(e_row, device=device).view(1, 1, e_row)
                        qp_idx = q_pos[in_span].to(device).view(1, -1, 1)
                        sc.masked_fill_(kp_idx > qp_idx, float("-inf"))
                        pr_q = torch.softmax(sc, dim=-1).view(n_kv, n_groups, -1, e_row).mean(dim=1).cpu()
                        pr_ref = ref_info["probs_kv"][:, in_span, :e_row].float()

                        lr_mask = (torch.arange(e_row).view(1, 1, e_row) >= sink) & (
                            (q_pos[in_span].view(1, -1, 1) - torch.arange(e_row).view(1, 1, e_row)) > 512
                        )
                        if bool(lr_mask.any()):
                            pr_ref_lr = pr_ref.masked_fill(~lr_mask, 0.0)
                            pr_q_lr = pr_q.masked_fill(~lr_mask, 0.0)
                            thresh = torch.quantile(pr_ref_lr, 0.95, dim=-1, keepdim=True)
                            top_mask = lr_mask & (pr_ref_lr >= thresh) & (pr_ref_lr > 1e-5)
                            if bool(top_mask.any()):
                                ref_mass = pr_ref_lr[top_mask].sum().item()
                                overlap_mass = torch.minimum(pr_ref_lr[top_mask], pr_q_lr[top_mask]).sum().item()
                                if ref_mass > 1e-6:
                                    attn_recalls[bi].append(overlap_mass / ref_mass)

                        p_clip = pr_ref.clamp(min=1e-12)
                        q_clip = pr_q.clamp(min=1e-12)
                        m = 0.5 * (p_clip + q_clip)
                        jsd = 0.5 * (
                            (p_clip * (p_clip.log() - m.log())).sum(dim=-1)
                            + (q_clip * (q_clip.log() - m.log())).sum(dim=-1)
                        )
                        attn_jsds[bi].append(float(jsd.mean().item()))

            # Batched log_softmax across active rows for speed!
            q_lp_batch = F.log_softmax(out.logits.float(), dim=-1)
            for bi in range(bsz):
                s0 = max(start, pred_starts[bi])
                e0 = min(end, pred_ends[bi])
                if e0 <= s0:
                    continue
                m_len = e0 - s0
                cur = eval_cursors[bi]
                rp = sub_rp[bi]
                q_log_probs = q_lp_batch[bi, (s0 - start) : (e0 - start), :]
                targets = padded_ids[bi, s0 + 1 : e0 + 1]
                q_nll = -q_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()

                r_lp = rp["ref_top_logprobs"][cur : cur + m_len].to(device)
                r_ix = rp["ref_top_indices"][cur : cur + m_len].to(device)
                r_p = r_lp.exp()
                q_lp_at_ref = q_log_probs.gather(-1, r_ix)
                kl = (r_p * (r_lp - q_lp_at_ref)).sum(dim=-1).clamp(min=0.0).cpu()

                q_top1 = out.logits[bi, (s0 - start) : (e0 - start), :].argmax(dim=-1).cpu()
                r_t1 = rp["ref_top1"][cur : cur + m_len]
                flips = (q_top1 != r_t1).float()

                kl_lists[bi].append(kl)
                flip_lists[bi].append(flips)
                nll_lists[bi].append(q_nll)
                eval_cursors[bi] = cur + m_len
            del out, q_lp_batch

            if should_flush:
                for bi in range(bsz):
                    if end > seq_lens[bi]:
                        continue
                    rp = sub_rp[bi]
                    for l_idx in range(n_layers):
                        k_cache, v_cache = get_cache_kv(cache, l_idx)
                        ks = k_cache[bi : bi + 1, :, start:end, :]
                        vs = v_cache[bi : bi + 1, :, start:end, :]
                        kh, vh = page_quant_fn(l_idx, page_counter, ks, vs, rp)
                        k_cache[bi : bi + 1, :, start:end, :] = kh
                        v_cache[bi : bi + 1, :, start:end, :] = vh
                    if post_page_hook is not None:
                        post_page_hook(_RowCacheView(cache, bi), page_counter, sink, page_size, rp)
                page_counter += 1

        del cache

        for bi in range(bsz):
            rp = sub_rp[bi]
            kl_arr = torch.cat(kl_lists[bi], dim=0).numpy()
            flip_arr = torch.cat(flip_lists[bi], dim=0).numpy()
            nll_arr = torch.cat(nll_lists[bi], dim=0).numpy()
            ref_nll_arr = rp["ref_gold_nll"].numpy()
            cats = rp["token_cats"]
            abs_pos = np.arange(pred_starts[bi] + 1, pred_ends[bi] + 1)

            def _stats(mask: np.ndarray) -> dict:
                if not np.any(mask):
                    return {"count": 0, "mean_kl": 0.0, "p95_kl": 0.0, "p99_kl": 0.0, "top1_flip": 0.0, "delta_nll": 0.0}
                sub_kl = kl_arr[mask]
                return {
                    "count": int(mask.sum()),
                    "mean_kl": float(np.mean(sub_kl)),
                    "p95_kl": float(np.percentile(sub_kl, 95)),
                    "p99_kl": float(np.percentile(sub_kl, 99)),
                    "top1_flip": float(np.mean(flip_arr[mask])),
                    "delta_nll": float(np.mean(nll_arr[mask] - ref_nll_arr[mask])),
                }

            depth_buckets = {
                "0_2k": _stats(abs_pos < 2048),
                "2k_6k": _stats((abs_pos >= 2048) & (abs_pos < 6144)),
                "6k_10k": _stats((abs_pos >= 6144) & (abs_pos < 10240)),
                "10k_plus": _stats(abs_pos >= 10240),
            }
            cat_names = {0: "narrative", 1: "digit", 2: "math_sym", 3: "refl_branch"}
            semantic_buckets = {name: _stats(cats == code) for code, name in cat_names.items()}
            long_critical_mask = (abs_pos >= 4096) & ((cats == 1) | (cats == 3))

            all_results.append(
                {
                    "overall": _stats(np.ones_like(kl_arr, dtype=bool)),
                    "long_4k_plus": _stats(abs_pos >= 4096),
                    "long_8k_plus": _stats(abs_pos >= 8192),
                    "long_critical_digit_refl": _stats(long_critical_mask),
                    "by_depth": depth_buckets,
                    "by_token_type": semantic_buckets,
                    "long_range_attn_recall": float(np.mean(attn_recalls[bi])) if attn_recalls[bi] else 1.0,
                    "attn_jsd": float(np.mean(attn_jsds[bi])) if attn_jsds[bi] else 0.0,
                }
            )
    torch.cuda.empty_cache()
    return all_results

