"""Kernel microbenchmark. Do not claim speedup unless S2b median < S0 median."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks
from tests.fused_mixed.kernels.fused_decode_single import fused_decode_single_torch
from tests.fused_mixed.kernels.fused_decode_split import fused_decode_split_torch
from tests.fused_mixed.pack_sequence import pack_kv_pages
from tests.fused_mixed.references.sdpa_bf16 import sdpa_bf16
from tests.fused_mixed.references.unpack_reference import unpack_to_sdpa
from tests.fused_mixed.layout.storage_accounting import account_packed_kv


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time(fn, warmup=8, iters=50) -> dict:
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return {
        "median_ms": statistics.median(samples),
        "p50_ms": samples[len(samples) // 2],
        "p95_ms": samples[int(0.95 * (len(samples) - 1))],
        "n": len(samples),
    }


def run_one(tokens=2048, batch=1, hq=32, hkv=8, device="cpu"):
    torch.manual_seed(0)
    d = 128
    q = torch.randn(batch, hq, 1, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(batch, hkv, tokens, d, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    levels = np.zeros((hkv, d), dtype=np.int64)
    levels[:, :3] = 2
    levels[:, 3:40] = 1
    wo = torch.rand(hkv, d, device="cpu")
    perm, inv, wb = precompute_wo_sorted_blocks(wo.unsqueeze(0))
    if batch != 1:
        return {"skipped": "packer_requires_B1", "tokens": tokens, "batch": batch}
    k_pages, v_pages, permutation, _, _ = pack_kv_pages(
        k.cpu(), v.cpu(), levels, wo, perm[0], inv[0], wb[0]
    )
    storage = account_packed_kv(k_pages, v_pages, permutation).as_dict()
    s0 = _time(lambda: sdpa_bf16(q.cpu(), k.cpu(), v.cpu(), valid_tokens=tokens))
    s1 = _time(lambda: unpack_to_sdpa(q.cpu(), k_pages, v_pages, valid_tokens=tokens, fp32_reference=True))
    s2a = _time(lambda: fused_decode_single_torch(q.cpu(), k_pages, v_pages, valid_tokens=tokens))
    n_splits = min(8, len(k_pages))
    s2b = _time(lambda: fused_decode_split_torch(q.cpu(), k_pages, v_pages, n_splits=n_splits, valid_tokens=tokens))
    claim_attn_accel = s2b["median_ms"] < s0["median_ms"]
    return {
        "tokens": tokens,
        "batch": batch,
        "device": device,
        "ncu": "not_collected",
        "nsys": "not_collected",
        "storage": storage,
        "S0": s0,
        "S1": s1,
        "S2a": s2a,
        "S2b": s2b,
        "s2b_faster_than_s0": claim_attn_accel,
        "claim": (
            "Attention Latency Acceleration"
            if claim_attn_accel
            else "no Attention Latency Acceleration vs S0; fused benefit vs S1 only if S2b < S1"
        ),
    }


def main():
    out = Path("tests/fused_mixed/artifacts/microbench_smoke.json")
    results = [run_one(tokens=256, batch=1, hq=8, hkv=2, device="cpu")]
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2)[:4000])


if __name__ == "__main__":
    main()
