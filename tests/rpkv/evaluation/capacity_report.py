"""KV capacity / concurrency under fixed VRAM budget (measured bytes + estimate)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FUSED = ROOT / "tests/fused_mixed/artifacts"
OUT = ROOT / "tests/rpkv/results/paper/tables"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bench = json.loads((FUSED / "cuda_graph_bench.json").read_text())
    # DeepSeek-R1-Distill-Llama-8B: L=32, Hkv=8, D=128
    bf16_bytes_per_tok = 32 * 8 * 128 * 2 * 2  # K+V, bf16
    rows = []
    for r in bench:
        if not isinstance(r, dict) or "storage" not in r:
            continue
        T = r["tokens"]
        packed = r["storage"]["total"]
        bf16 = bf16_bytes_per_tok * T
        # Fixed budget example: 40 GiB KV pool
        budget = 40 * (1024 ** 3)
        conc_bf16 = budget // bf16
        conc_packed = budget // packed
        rows.append({
            "tokens": T,
            "bf16_kv_bytes": bf16,
            "packed_kv_bytes": packed,
            "nominal_kv_bits": r["storage"].get("kv_effective_bits"),
            "compression_ratio_vs_bf16": bf16 / packed,
            "fixed_budget_bytes": budget,
            "max_concurrency_bf16": int(conc_bf16),
            "max_concurrency_packed": int(conc_packed),
            "concurrency_gain": float(conc_packed) / max(float(conc_bf16), 1.0),
            "note": "Concurrency from byte budget only; excludes activations/fragmentation",
        })
    e2e = {}
    ep = FUSED / "e2e_tpot_bench.json"
    if ep.exists():
        e2e = json.loads(ep.read_text())
    out = {
        "capacity_rows": rows,
        "e2e_tpot": {
            "ttft_median_ms": (e2e.get("ttft_ms") or {}).get("median"),
            "tpot_median_ms": (e2e.get("tpot_ms") or {}).get("median"),
            "tpot_p95_ms": (e2e.get("tpot_ms") or {}).get("p95"),
            "aggregate_tokens_per_s_proxy": (
                1000.0 / (e2e.get("tpot_ms") or {}).get("median")
                if (e2e.get("tpot_ms") or {}).get("median")
                else None
            ),
        },
        "claim_gate": "Attention-vs-S0 only if S2 median < S0",
    }
    path = OUT / "capacity.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:3000])


if __name__ == "__main__":
    main()
