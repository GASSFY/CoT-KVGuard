"""CUDA Graph microbench with independent-batch Median reporting.

1000 replays amortize host launch; they are NOT 1000 independent latency observations.
P50/P95 require enough independent measurement batches.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks
from tests.fused_mixed.kernels.packed_attention_triton import packed_fused_decode
from tests.fused_mixed.pack_sequence import pack_kv_pages
from tests.fused_mixed.references.sdpa_bf16 import sdpa_bf16
from tests.fused_mixed.references.unpack_reference import unpack_to_sdpa
from tests.fused_mixed.layout.storage_accounting import account_packed_kv


def _sync():
    torch.cuda.synchronize()


def measure_independent_batches(fn, *, n_batches=5, replays_per_batch=1000, warmup_batches=1) -> dict:
    """Each batch: warmup capture optional, then timed loop of replays; record batch mean ms/call."""
    batch_means = []
    for bi in range(n_batches + warmup_batches):
        # Warm the callable
        for _ in range(8):
            fn()
        _sync()
        t0 = time.perf_counter()
        for _ in range(replays_per_batch):
            fn()
        _sync()
        elapsed = time.perf_counter() - t0
        mean_ms = (elapsed / replays_per_batch) * 1e3
        if bi >= warmup_batches:
            batch_means.append(mean_ms)
    batch_means.sort()
    return {
        "n_independent_batches": len(batch_means),
        "replays_per_batch": replays_per_batch,
        "batch_means_ms": batch_means,
        "median_ms": statistics.median(batch_means),
        "p50_ms": batch_means[len(batch_means) // 2],
        "p95_ms": batch_means[min(len(batch_means) - 1, int(0.95 * (len(batch_means) - 1)))],
        "observation_definition": (
            "independent_batch_mean_latency; 1000 replays amortize host launch only"
        ),
    }


def run_config(tokens=2048, hq=8, hkv=2, n_batches=5, replays=256):
    torch.manual_seed(0)
    d = 128
    device = "cuda"
    q = torch.randn(1, hq, 1, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, hkv, tokens, d, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    levels = np.zeros((hkv, d), dtype=np.int64)
    levels[:, :3] = 2
    levels[:, 3:40] = 1
    wo = torch.rand(hkv, d)
    perm, inv, wb = precompute_wo_sorted_blocks(wo.unsqueeze(0))
    k_pages, v_pages, permutation, _, _ = pack_kv_pages(
        k.cpu(), v.cpu(), levels, wo, perm[0], inv[0], wb[0]
    )
    storage = account_packed_kv(k_pages, v_pages, permutation).as_dict()
    # Pre-upload once so capture does not host→device copy.
    k_gpu = [p.to(device) for p in k_pages]
    v_gpu = [p.to(device) for p in v_pages]
    _sync()

    def s0():
        return sdpa_bf16(q, k, v, valid_tokens=tokens)

    def _try_graph(fn, *, n_batches, replays):
        fn()
        _sync()
        try:
            g = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(g, stream=stream):
                fn()
            stats = measure_independent_batches(lambda: g.replay(), n_batches=n_batches, replays_per_batch=replays)
            stats["cudagraph"] = True
            return stats
        except Exception as exc:
            stats = measure_independent_batches(
                fn, n_batches=n_batches, replays_per_batch=max(32, replays // 4)
            )
            stats["cudagraph"] = False
            stats["cudagraph_error"] = str(exc)
            return stats

    s0_stats = _try_graph(s0, n_batches=n_batches, replays=replays)

    s1_stats = measure_independent_batches(
        lambda: unpack_to_sdpa(q.cpu(), k_pages, v_pages, valid_tokens=tokens, fp32_reference=True),
        n_batches=max(3, n_batches // 2),
        replays_per_batch=max(32, replays // 8),
        warmup_batches=1,
    )

    results = {
        "tokens": tokens,
        "storage": storage,
        "S0_cudagraph": s0_stats,
        "S1_unpack_cpu": s1_stats,
        "labels": ["Compression", "Fused-vs-S1", "Attention-vs-S0", "Serving-throughput"],
    }
    for sched in ("plane_driven", "mask_driven"):
        def make_fn(sched=sched):
            return lambda: packed_fused_decode(
                q, k_gpu, v_gpu, v_schedule=sched, n_splits=min(8, len(k_gpu)), valid_tokens=tokens
            )

        # S2b path has host-side Python syncs (mask/.item); independent-batch Median only.
        fn = make_fn()
        stats = measure_independent_batches(
            fn, n_batches=n_batches, replays_per_batch=max(32, replays // 4)
        )
        stats["cudagraph"] = False
        stats["cudagraph_note"] = (
            "S2b correctness path uses host syncs; report independent-batch Median (not graph replays)"
        )
        results[f"S2b_{sched}"] = stats
        results[f"S2b_{sched}_faster_than_S0"] = stats["median_ms"] < s0_stats["median_ms"]

    results["claim"] = (
        "Attention Latency Acceleration"
        if results.get("S2b_plane_driven_faster_than_S0")
        else "no Attention Latency Acceleration vs S0 in this config"
    )
    results["e2e_note"] = (
        "Kernel microbench only; E2E TTFT/TPOT requires serving harness. "
        "Do not claim Attention speedup unless S2b median < S0."
    )
    return results


def _merge_write(out_path: Path, row: dict):
    existing = []
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            if not isinstance(existing, list):
                existing = []
        except Exception:
            existing = []
    by_t = {r.get("tokens"): r for r in existing if isinstance(r, dict)}
    by_t[row.get("tokens")] = row
    merged = [by_t[t] for t in sorted(by_t)]
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def main():
    import argparse
    import subprocess

    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=None, help="Single length; omit to fork 2K+8K")
    parser.add_argument("--n-batches", type=int, default=5)
    parser.add_argument("--replays", type=int, default=128)
    args = parser.parse_args()
    out_path = ROOT / "tests/fused_mixed/artifacts/cuda_graph_bench.json"

    if args.tokens is None:
        # Fresh process per length avoids leftover CUDA-graph capture state.
        for tokens in (2048, 8192):
            rc = subprocess.call(
                [sys.executable, str(Path(__file__)), "--tokens", str(tokens),
                 "--n-batches", str(args.n_batches), "--replays", str(args.replays)],
                cwd=str(ROOT),
            )
            if rc != 0:
                raise SystemExit(rc)
        print(out_path.read_text()[:5000])
        return

    try:
        row = run_config(tokens=args.tokens, n_batches=args.n_batches, replays=args.replays)
    except torch.cuda.OutOfMemoryError:
        row = {"tokens": args.tokens, "status": "OOM"}
        torch.cuda.empty_cache()
    merged = _merge_write(out_path, row)
    print(json.dumps(row, indent=2)[:4000])
    print(f"wrote {out_path} n={len(merged)}")


if __name__ == "__main__":
    main()
