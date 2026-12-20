"""E2E TTFT / per-token TPOT with independent observations (not CUDA-graph replays).

Uses BF16 SDPA decode loop as S0 serving proxy. Packed S2b is kernel-only elsewhere;
do not claim Attention acceleration unless S2b median < S0 in cuda_graph_bench.json.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    ys = sorted(xs)
    idx = min(len(ys) - 1, max(0, int(round(p * (len(ys) - 1)))))
    return ys[idx]


@torch.inference_mode()
def measure_e2e(
    model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    prompt: str = "Solve step by step: what is 17*19?",
    max_new: int = 64,
    n_runs: int = 5,
) -> dict:
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    ttfts, tpots = [], []
    for run in range(n_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1e3
        past = out.past_key_values
        logits = out.logits[:, -1:]
        token_lats = []
        cur = logits.argmax(-1)
        for _ in range(max_new - 1):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            step = model(input_ids=cur, past_key_values=past, use_cache=True)
            torch.cuda.synchronize()
            token_lats.append((time.perf_counter() - t1) * 1e3)
            past = step.past_key_values
            cur = step.logits[:, -1:].argmax(-1)
        ttfts.append(ttft_ms)
        tpots.extend(token_lats)
    return {
        "model": model_name,
        "n_runs": n_runs,
        "max_new": max_new,
        "observation_definition": "independent_run TTFT; independent per-token decode steps for TPOT",
        "ttft_ms": {
            "n": len(ttfts),
            "median": statistics.median(ttfts),
            "p50": percentile(ttfts, 0.50),
            "p95": percentile(ttfts, 0.95),
            "samples": ttfts,
        },
        "tpot_ms": {
            "n": len(tpots),
            "median": statistics.median(tpots),
            "p50": percentile(tpots, 0.50),
            "p95": percentile(tpots, 0.95),
        },
        "labels": ["Compression", "Fused-vs-S1", "Attention-vs-S0", "Serving-throughput"],
        "claim_gate": "Attention-vs-S0 only if S2b median < S0 in cuda_graph_bench.json",
    }


def main():
    out = measure_e2e()
    path = ROOT / "tests/fused_mixed/artifacts/e2e_tpot_bench.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:2500])


if __name__ == "__main__":
    main()
