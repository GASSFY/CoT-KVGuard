"""Compare offline head priors calibrated on 2/4/8/16/32 s1K-1.1 traces.

Runs each selected trace once, then aggregates nested prefixes so N=2 ⊂ 4 ⊂ 8 ⊂ …
This isolates whether more calibration traces stabilize the static head-mass prior,
and whether within-layer head scores are too close (easy oscillation under resampling).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cot_kvguard.models import get_adapter
from cot_kvguard.presets import sweet_271


COUNTS = (2, 4, 8, 16, 32)


def _build_response(row: dict) -> str:
    traj = str(row.get("deepseek_thinking_trajectory") or "").strip()
    att = str(row.get("deepseek_attempt") or "").strip()
    if not traj:
        return ""
    return f"{traj}\n</think>\n{att}" if att else traj


def select_nested_traces(
    tokenizer,
    *,
    dataset_path: str = "simplescaling/s1K-1.1",
    split: str = "train",
    min_resp_tokens: int = 6500,
    max_resp_tokens: int = 11000,
    max_traces: int = 32,
    seed: int = 0,
    selection: str = "length_order",
) -> list[dict]:
    """Select nested calibration traces.

    ``length_order`` (default): KV-try rule — keep rows whose response tokens fall in
    [min_resp_tokens, max_resp_tokens], take the first ``max_traces`` in dataset order.
    ``shuffle``: shuffle all long-enough rows with ``seed``, then take a prefix.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_path, split=split)
    candidates: list[dict] = []
    for idx, row in enumerate(ds):
        question = str(row.get("question") or "").strip()
        response = _build_response(row)
        if not question or not response:
            continue
        n_tok = len(tokenizer(response, add_special_tokens=False).input_ids)
        if selection == "length_order":
            if not (min_resp_tokens <= n_tok <= max_resp_tokens):
                continue
        elif selection == "shuffle":
            if n_tok < 2048:
                continue
        else:
            raise ValueError(f"Unknown selection mode: {selection}")
        candidates.append(
            {
                "id": f"s1k_calib_{idx}",
                "dataset_index": idx,
                "prompt": question,
                "response": response,
                "n_resp_tokens": n_tok,
            }
        )
        if selection == "length_order" and len(candidates) >= max_traces:
            break

    if selection == "shuffle":
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(candidates))
        candidates = [candidates[int(i)] for i in order[:max_traces]]

    if len(candidates) < max_traces:
        raise RuntimeError(
            f"Only found {len(candidates)} usable traces, need {max_traces} "
            f"(selection={selection})"
        )
    return candidates[:max_traces]


@torch.inference_mode()
def measure_trace_head_mass(
    model,
    tokenizer,
    row: dict,
    *,
    sink: int = 32,
    max_cal_len: int = 8192,
) -> torch.Tensor | None:
    """Return long-range retrieval mass ``[L, H_kv]`` for one trace, or None if too short."""
    from cot_kvguard.probe_runner import _rotary_fn_for_model

    device = next(model.parameters()).device
    n_l = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_g = n_q // n_kv
    d = model.config.hidden_size // n_q
    scale = float(d ** -0.5)
    apply_rotary = _rotary_fn_for_model(model)

    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    p_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
    r_ids = tokenizer(row["response"], add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p_ids, r_ids], dim=1)[:, :max_cal_len].to(device)
    if ids.shape[1] < 2048:
        return None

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
    try:
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
        torch.cuda.empty_cache()
    return cur_mass


def head_weights_from_prior(prior: torch.Tensor) -> torch.Tensor:
    """Same mapping used by ``build_k_level_map`` for ``kh_mode=offline_prior``."""
    hm = prior.float()
    hm_norm = hm / (hm.mean() + 1e-8)
    return 0.30 + 0.70 * hm_norm.clamp(min=0.0).sqrt()


def synthetic_bit_budget_per_head(prior: torch.Tensor, *, k_target_bits: float = 2.92, k_int8_frac: float = 0.02) -> np.ndarray:
    """Allocate bits with flat channel sensitivity so only the prior drives head quotas.

    Returns mean data-bits per channel for each ``[L, H_kv]`` head under the global
    INT8/INT4/INT2 sort used by CoT-KVGuard.
    """
    n_l, n_h = prior.shape
    d = 128
    head_w = head_weights_from_prior(prior).numpy()  # [L, H]
    # flat channel scores inside each head -> head_weight alone ranks channels across heads
    ch_norm = np.ones((n_l, n_h, d), dtype=np.float64)
    global_score = (head_w[:, :, None] * ch_norm).reshape(-1)
    total_c = n_l * n_h * d
    n_int8 = int(round(total_c * k_int8_frac))
    rem_extra = (k_target_bits - 2.0) * total_c - n_int8 * 6.0
    n_int4 = max(0, min(total_c - n_int8, int(round(rem_extra / 2.0))))
    order = np.argsort(-global_score)
    levels = np.zeros(total_c, dtype=np.int64)
    levels[order[:n_int8]] = 2
    levels[order[n_int8 : n_int8 + n_int4]] = 1
    levels = levels.reshape(n_l, n_h, d)
    bits = np.where(levels == 2, 8.0, np.where(levels == 1, 4.0, 2.0))
    return bits.mean(axis=-1)  # [L, H]


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize_dispersion(masses: torch.Tensor) -> dict:
    """``masses`` shape ``[N, L, H]`` — per-trace head scores."""
    x = masses.numpy()
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    cv = std / (np.abs(mean) + 1e-8)
    # within-layer relative range of mean prior: (max-min)/mean
    layer_spread = []
    for l_i in range(mean.shape[0]):
        row = mean[l_i]
        layer_spread.append(float((row.max() - row.min()) / (row.mean() + 1e-8)))
    # pairwise trace correlation of flattened head vectors
    flat = x.reshape(x.shape[0], -1)
    pair_corrs = []
    for i in range(flat.shape[0]):
        for j in range(i + 1, flat.shape[0]):
            if flat[i].std() < 1e-12 or flat[j].std() < 1e-12:
                continue
            pair_corrs.append(float(np.corrcoef(flat[i], flat[j])[0, 1]))
    return {
        "per_head_cv_mean": float(cv.mean()),
        "per_head_cv_p90": float(np.quantile(cv, 0.90)),
        "per_head_cv_max": float(cv.max()),
        "within_layer_rel_range_mean": float(np.mean(layer_spread)),
        "within_layer_rel_range_p90": float(np.quantile(layer_spread, 0.90)),
        "trace_pairwise_corr_mean": float(np.mean(pair_corrs)) if pair_corrs else float("nan"),
        "trace_pairwise_corr_min": float(np.min(pair_corrs)) if pair_corrs else float("nan"),
        "mean_head_score": float(mean.mean()),
        "std_across_heads": float(mean.std()),
    }


def compare_priors(priors: dict[int, torch.Tensor], ref_n: int = 32) -> dict:
    ref = priors[ref_n]
    ref_w = head_weights_from_prior(ref)
    ref_bits = synthetic_bit_budget_per_head(ref)
    out = {}
    counts = sorted(priors)
    for n in counts:
        p = priors[n]
        w = head_weights_from_prior(p)
        bits = synthetic_bit_budget_per_head(p)
        diff = (p - ref).abs()
        wdiff = (w - ref_w).abs()
        bdiff = np.abs(bits - ref_bits)
        # head-rank agreement vs ref inside each layer
        layer_spearman = [
            spearman_corr(p[l].numpy(), ref[l].numpy()) for l in range(p.shape[0])
        ]
        out[str(n)] = {
            "vs_ref": {
                "ref_n": ref_n,
                "prior_max_abs": float(diff.max()),
                "prior_mean_abs": float(diff.mean()),
                "prior_corr": float(torch.corrcoef(torch.stack([p.reshape(-1), ref.reshape(-1)]))[0, 1]),
                "weight_max_abs": float(wdiff.max()),
                "weight_mean_abs": float(wdiff.mean()),
                "bits_max_abs": float(bdiff.max()),
                "bits_mean_abs": float(bdiff.mean()),
                "layer_spearman_mean": float(np.nanmean(layer_spearman)),
                "layer_spearman_min": float(np.nanmin(layer_spearman)),
                "bit_budget_changed_heads": int((bdiff > 1e-9).sum()),
            },
            "head_weight_stats": {
                "min": float(w.min()),
                "max": float(w.max()),
                "mean": float(w.mean()),
                "std": float(w.std()),
                "p10": float(torch.quantile(w.reshape(-1), 0.10)),
                "p90": float(torch.quantile(w.reshape(-1), 0.90)),
            },
        }
    # consecutive deltas N -> 2N
    consecutive = {}
    for a, b in zip(counts, counts[1:]):
        pa, pb = priors[a], priors[b]
        d = (pa - pb).abs()
        consecutive[f"{a}_to_{b}"] = {
            "prior_max_abs": float(d.max()),
            "prior_mean_abs": float(d.mean()),
            "prior_corr": float(torch.corrcoef(torch.stack([pa.reshape(-1), pb.reshape(-1)]))[0, 1]),
            "layer_spearman_mean": float(
                np.nanmean([spearman_corr(pa[l].numpy(), pb[l].numpy()) for l in range(pa.shape[0])])
            ),
            "bits_mean_abs": float(
                np.abs(synthetic_bit_budget_per_head(pa) - synthetic_bit_budget_per_head(pb)).mean()
            ),
        }
    out["consecutive"] = consecutive
    return out


def print_report(payload: dict) -> None:
    print("\n=== Calibration set (nested prefixes) ===")
    for n in COUNTS:
        ids = payload["calibration_ids"][str(n)]
        print(f"N={n:>2}: {ids}")

    disp = payload["dispersion"]
    print("\n=== Per-trace head-score dispersion (all 32 traces) ===")
    for k, v in disp.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n=== Prior vs N=32 reference ===")
    print(
        f"{'N':>4} {'corr':>8} {'mean|Δ|':>10} {'max|Δ|':>10} "
        f"{'w_mean|Δ|':>10} {'bits_mean|Δ|':>12} {'ρ_layer':>8} {'#Δheads':>8}"
    )
    for n in COUNTS:
        vs = payload["comparisons"][str(n)]["vs_ref"]
        print(
            f"{n:>4} {vs['prior_corr']:8.4f} {vs['prior_mean_abs']:10.6f} {vs['prior_max_abs']:10.6f} "
            f"{vs['weight_mean_abs']:10.6f} {vs['bits_mean_abs']:12.6f} "
            f"{vs['layer_spearman_mean']:8.4f} {vs['bit_budget_changed_heads']:8d}"
        )

    print("\n=== Consecutive stability (N → 2N) ===")
    for key, vs in payload["comparisons"]["consecutive"].items():
        print(
            f"  {key}: corr={vs['prior_corr']:.4f} mean|Δ|={vs['prior_mean_abs']:.6f} "
            f"max|Δ|={vs['prior_max_abs']:.6f} layer_ρ={vs['layer_spearman_mean']:.4f} "
            f"bits_mean|Δ|={vs['bits_mean_abs']:.6f}"
        )

    # Highlight layers where mean head scores are flattest / noisiest
    print("\n=== Within-layer head closeness on N=32 prior ===")
    prior32 = np.array(payload["priors"]["32"], dtype=np.float64)
    rows = []
    for l_i, row in enumerate(prior32):
        rel = (row.max() - row.min()) / (row.mean() + 1e-8)
        cv = row.std() / (row.mean() + 1e-8)
        rows.append((rel, cv, l_i, row))
    rows.sort()
    print("  flattest 5 layers (small relative range → heads look alike):")
    for rel, cv, l_i, row in rows[:5]:
        print(f"    L{l_i:02d}: rel_range={rel:.4f} cv={cv:.4f} heads={np.array2string(row, precision=4)}")
    print("  sharpest 5 layers:")
    for rel, cv, l_i, row in rows[-5:][::-1]:
        print(f"    L{l_i:02d}: rel_range={rel:.4f} cv={cv:.4f} heads={np.array2string(row, precision=4)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sink", type=int, default=32)
    parser.add_argument("--max-cal-len", type=int, default=8192)
    parser.add_argument(
        "--selection",
        choices=("length_order", "shuffle"),
        default="length_order",
        help="length_order = KV-try nested filter; shuffle = seeded shuffle of long traces",
    )
    parser.add_argument("--min-resp-tokens", type=int, default=6500)
    parser.add_argument("--max-resp-tokens", type=int, default=11000)
    parser.add_argument("--output", type=Path, default=Path("results/prior_sample_count_head_compare.json"))
    parser.add_argument("--save-priors-dir", type=Path, default=Path("artifacts/prior_sample_counts"))
    args = parser.parse_args()

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    adapter.validate(model)

    traces = select_nested_traces(
        tokenizer,
        max_traces=max(COUNTS),
        seed=args.seed,
        selection=args.selection,
        min_resp_tokens=args.min_resp_tokens,
        max_resp_tokens=args.max_resp_tokens,
    )
    print(f"[select] {len(traces)} traces via {args.selection}", flush=True)
    for t in traces:
        print(f"  {t['id']} idx={t['dataset_index']} resp_tokens={t['n_resp_tokens']}", flush=True)

    per_trace: list[torch.Tensor] = []
    for i, row in enumerate(traces):
        print(f"[measure] {i+1}/{len(traces)} {row['id']} ...", flush=True)
        mass = measure_trace_head_mass(
            model, tokenizer, row, sink=args.sink, max_cal_len=args.max_cal_len
        )
        if mass is None:
            raise RuntimeError(f"Trace {row['id']} produced no usable mass (<2048 tokens after concat)")
        per_trace.append(mass)
        print(
            f"  mean={float(mass.mean()):.5f} std={float(mass.std()):.5f} "
            f"min={float(mass.min()):.5f} max={float(mass.max()):.5f}",
            flush=True,
        )

    stack = torch.stack(per_trace, dim=0)  # [32, L, H]
    priors = {n: stack[:n].mean(dim=0) for n in COUNTS}
    cfg = sweet_271()

    args.save_priors_dir.mkdir(parents=True, exist_ok=True)
    for n, prior in priors.items():
        path = args.save_priors_dir / f"offline_head_prior_n{n}.pt"
        torch.save(
            {
                "head_prior": prior.cpu(),
                "metadata": {
                    "model": args.model,
                    "seed": args.seed,
                    "selection": args.selection,
                    "num_samples": n,
                    "trace_ids": [t["id"] for t in traces[:n]],
                    "sink": args.sink,
                    "max_cal_len": args.max_cal_len,
                    "shape": list(prior.shape),
                },
            },
            path,
        )

    payload = {
        "model": args.model,
        "seed": args.seed,
        "selection": args.selection,
        "min_resp_tokens": args.min_resp_tokens,
        "max_resp_tokens": args.max_resp_tokens,
        "sink": args.sink,
        "max_cal_len": args.max_cal_len,
        "k_target_bits": cfg.k_target_bits,
        "k_int8_frac": cfg.k_int8_frac,
        "calibration_ids": {str(n): [t["id"] for t in traces[:n]] for n in COUNTS},
        "trace_meta": [
            {
                "id": t["id"],
                "dataset_index": t["dataset_index"],
                "n_resp_tokens": t["n_resp_tokens"],
                "mean_mass": float(per_trace[i].mean()),
                "std_mass": float(per_trace[i].std()),
            }
            for i, t in enumerate(traces)
        ],
        "dispersion": summarize_dispersion(stack),
        "comparisons": compare_priors(priors, ref_n=32),
        "priors": {str(n): priors[n].tolist() for n in COUNTS},
        "per_trace_masses": [m.tolist() for m in per_trace],
        "note": (
            "Priors are nested means of the same measured traces. "
            "bit metrics use flat channel sensitivity so only head weights change allocation."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(payload)
    print(f"\n[saved] {args.output}")
    print(f"[saved] priors under {args.save_priors_dir}")


if __name__ == "__main__":
    main()
