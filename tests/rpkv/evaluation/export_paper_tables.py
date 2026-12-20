"""Build paper tables JSON+Markdown from completed paper results."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "tests/rpkv/results/paper"
TABLES = PAPER / "tables"
FUSED = ROOT / "tests/fused_mixed/artifacts"


def _load(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def tf_row(exp: str) -> dict | None:
    s = _load(PAPER / exp / "teacher_forcing" / "summary.json")
    if not s:
        return None
    o = (s.get("aggregate") or {}).get("overall") or {}
    boot = _load(PAPER / exp / "teacher_forcing" / "bootstrap_delta_nll.json")
    return {
        "exp": exp,
        "n": s.get("n_completed"),
        "delta_nll": o.get("delta_nll"),
        "mean_kl": o.get("mean_kl"),
        "attn_jsd": (s.get("aggregate") or {}).get("attn_jsd"),
        "attn_out_mse": (s.get("aggregate") or {}).get("attn_out_mse"),
        "long_range_attn_recall": (s.get("aggregate") or {}).get("long_range_attn_recall"),
        "bootstrap": (boot or {}).get("delta_nll_bootstrap"),
        "reused_from": s.get("reused_from"),
    }


def aime_row(exp: str, dataset: str) -> dict | None:
    s = _load(PAPER / exp / f"aime_{dataset}" / "summary.json")
    if not s:
        return None
    return {
        "exp": exp,
        "dataset": dataset,
        "n": s.get("n_completed"),
        "accuracy": s.get("accuracy"),
        "n_correct": s.get("n_correct"),
        "flips": len(s.get("flips_vs_ref") or s.get("flips_vs_a0") or []),
        "reused_from": s.get("reused_from"),
    }


def gsm_row(exp: str, max_new: int = 2048) -> dict | None:
    s = _load(PAPER / exp / f"gsm8k_max{max_new}" / "summary.json")
    if not s:
        return None
    return {
        "exp": exp,
        "accuracy": s.get("accuracy"),
        "buckets": s.get("buckets"),
        "n": s.get("n_completed"),
        "max_new_tokens": s.get("max_new_tokens"),
    }


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) if x is not None else "" for x in r) + " |")
    return "\n".join(lines) + "\n"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    exp1 = [tf_row(e) for e in ("Full", "K1", "K2", "V1", "V2")]
    exp2 = [tf_row(e) for e in ("BF16", "K-only", "V-only", "Full")]
    aime = []
    for e in ("Full", "BF16", "K-only", "V-only"):
        for ds in ("aime2025", "aime2024"):
            r = aime_row(e, ds)
            if r:
                aime.append(r)
    gsm = [gsm_row(e) for e in ("Full", "BF16") if gsm_row(e)]

    longctx = []
    for e in ("Full", "BF16"):
        s = _load(PAPER / "longctx" / e / "teacher_forcing" / "summary.json")
        if s:
            o = (s.get("aggregate") or {}).get("overall") or {}
            longctx.append({"exp": e, "max_cal_len": s.get("max_cal_len"), "delta_nll": o.get("delta_nll"), "n": s.get("n_completed")})

    bench = _load(FUSED / "cuda_graph_bench.json")
    e2e = _load(FUSED / "e2e_tpot_bench.json")
    iso = _load(PAPER / "iso_budget.json")
    capacity = _load(PAPER / "tables" / "capacity.json")

    payload = {
        "exp1_mechanism_ablation_tf": exp1,
        "exp2_kv_decomposition_tf": exp2,
        "exp3_aime": aime,
        "exp3_gsm8k": gsm,
        "exp3_longctx_tf": longctx,
        "exp4_cuda_graph_bench": bench,
        "exp4_e2e_tpot": e2e,
        "iso_budget": iso,
        "capacity": capacity,
        "claims": {
            "attention_acceleration": False,
            "note": "Only claim Attention acceleration if S2 median < S0; else Compression/Capacity only",
        },
    }
    # Infer claim from bench
    if isinstance(bench, list) and bench:
        faster = any(r.get("S2b_plane_driven_faster_than_S0") for r in bench if isinstance(r, dict))
        payload["claims"]["attention_acceleration"] = bool(faster)
        payload["claims"]["label"] = (
            "Attention Latency Acceleration" if faster else "Compression / Capacity only (no Attention speedup vs S0)"
        )

    (TABLES / "all_tables.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # Markdown
    md = ["# Paper Tables (sweet_271)\n"]
    md.append("## Exp1 Mechanism Ablation (TF ΔNLL)\n")
    md.append(md_table(
        ["ID", "n", "ΔNLL", "mean KL", "attn_out_mse", "LR recall"],
        [[r["exp"], r["n"], r["delta_nll"], r["mean_kl"], r.get("attn_out_mse"), r.get("long_range_attn_recall")]
         for r in exp1 if r],
    ))
    md.append("\n## Exp2 K/V Decomposition (TF)\n")
    md.append(md_table(
        ["ID", "n", "ΔNLL", "mean KL", "attn_out_mse", "LR recall"],
        [[r["exp"], r["n"], r["delta_nll"], r["mean_kl"], r.get("attn_out_mse"), r.get("long_range_attn_recall")]
         for r in exp2 if r],
    ))
    md.append("\n## Exp3 AIME (directional)\n")
    md.append(md_table(
        ["Exp", "Dataset", "n", "Acc", "Flips"],
        [[r["exp"], r["dataset"], r["n"], r["accuracy"], r["flips"]] for r in aime],
    ))
    md.append("\n## Exp3 GSM8K\n")
    md.append(md_table(
        ["Exp", "n", "Acc", "Buckets"],
        [[r["exp"], r["n"], r["accuracy"], json.dumps(r["buckets"])] for r in gsm if r],
    ))
    md.append("\n## Exp4 System\n")
    md.append(f"Claim: **{payload['claims'].get('label')}**\n\n")
    if isinstance(bench, list):
        md.append(md_table(
            ["tokens", "S0_med_ms", "S1_med_ms", "S2_plane_ms", "faster_than_S0"],
            [[
                r.get("tokens"),
                (r.get("S0_cudagraph") or {}).get("median_ms"),
                (r.get("S1_unpack_cpu") or {}).get("median_ms"),
                (r.get("S2b_plane_driven") or {}).get("median_ms"),
                r.get("S2b_plane_driven_faster_than_S0"),
            ] for r in bench if isinstance(r, dict) and "status" not in r or r.get("status") != "OOM"],
        ))
    (TABLES / "all_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", TABLES / "all_tables.json", TABLES / "all_tables.md")


if __name__ == "__main__":
    main()
