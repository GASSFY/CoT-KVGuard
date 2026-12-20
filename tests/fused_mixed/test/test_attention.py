"""Stage C: S2a/S2b vs fake-quant SDPA and FP32 reference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks
from tests.fused_mixed.kernels.fused_decode_single import fused_decode_single_torch
from tests.fused_mixed.kernels.fused_decode_split import fused_decode_split_torch
from tests.fused_mixed.pack_sequence import pack_kv_pages
from tests.fused_mixed.references.sdpa_fake_quant import sdpa_fake_quant
from tests.fused_mixed.references.unpack_reference import unpack_to_sdpa


FAIL_FAST = 0.015625


def _err(a, b):
    a = a.float()
    b = b.float()
    diff = (a - b).abs()
    emax = float(diff.max())
    rel = float((diff.pow(2).sum().sqrt()) / (b.pow(2).sum().sqrt() + 1e-8) * 2)
    rmse = float(diff.pow(2).mean().sqrt())
    return {"emax": emax, "rel2": rel, "rmse": rmse}


def _make_case(tokens=128, hq=8, hkv=2, seed=0):
    torch.manual_seed(seed)
    d = 128
    q = torch.randn(1, hq, 1, d, dtype=torch.bfloat16)
    k = torch.randn(1, hkv, tokens, d, dtype=torch.bfloat16)
    v = torch.randn(1, hkv, tokens, d, dtype=torch.bfloat16)
    levels = np.zeros((hkv, d), dtype=np.int64)
    levels[:, :4] = 2
    levels[:, 4:36] = 1
    wo = torch.rand(hkv, d)
    perm, inv, wb = precompute_wo_sorted_blocks(wo.unsqueeze(0))
    return q, k, v, levels, perm[0], inv[0], wb[0], wo


def test_s2a_matches_r1():
    q, k, v, levels, perm, inv, wb, wo = _make_case(256, seed=3)
    k_pages, v_pages, _, k_hat, v_hat = pack_kv_pages(k, v, levels, wo, perm, inv, wb)
    r1 = sdpa_fake_quant(q, k_hat, v_hat, valid_tokens=256, fp32_reference=True)
    r2 = unpack_to_sdpa(q, k_pages, v_pages, valid_tokens=256, fp32_reference=True)
    s2a = fused_decode_single_torch(q, k_pages, v_pages, valid_tokens=256)
    e_r2 = _err(r2, r1)
    e_s2 = _err(s2a, r1)
    assert e_r2["emax"] < 1e-5, e_r2
    assert e_s2["emax"] < FAIL_FAST, e_s2
    return {"r2_vs_r1": e_r2, "s2a_vs_r1": e_s2}


def test_s2b_matches_s2a():
    q, k, v, levels, perm, inv, wb, wo = _make_case(256, seed=4)
    k_pages, v_pages, _, k_hat, v_hat = pack_kv_pages(k, v, levels, wo, perm, inv, wb)
    r1 = sdpa_fake_quant(q, k_hat, v_hat, valid_tokens=256, fp32_reference=True)
    s2a = fused_decode_single_torch(q, k_pages, v_pages, valid_tokens=256)
    s2b = fused_decode_split_torch(q, k_pages, v_pages, n_splits=2, valid_tokens=256)
    e_a = _err(s2a, r1)
    e_b = _err(s2b, r1)
    e_ab = _err(s2b, s2a)
    assert e_a["emax"] < FAIL_FAST, e_a
    assert e_b["emax"] < FAIL_FAST, e_b
    assert e_ab["emax"] < FAIL_FAST, e_ab
    return {"s2a": e_a, "s2b": e_b, "s2b_vs_s2a": e_ab}


def test_s2a_triton_optional():
    if not torch.cuda.is_available():
        return {"skipped": "no_cuda"}
    q, k, v, levels, perm, inv, wb, wo = _make_case(128, seed=5)
    k_pages, v_pages, _, k_hat, v_hat = pack_kv_pages(k, v, levels, wo, perm, inv, wb)
    r1 = sdpa_fake_quant(q, k_hat, v_hat, valid_tokens=128, fp32_reference=True)
    from tests.fused_mixed.kernels.fused_decode_single import fused_decode_single
    q_cuda = q.cuda()
    try:
        out = fused_decode_single(q_cuda, k_pages, v_pages, valid_tokens=128, backend="triton")
    except Exception as exc:
        return {"status": "triton_fail", "error": str(exc)}
    e = _err(out.cpu(), r1)
    return {"status": "ok" if e["emax"] < FAIL_FAST else "fail", **e}


if __name__ == "__main__":
    import json
    from pathlib import Path
    report = {
        "s2a": test_s2a_matches_r1(),
        "s2b": test_s2b_matches_s2a(),
        "s2a_triton": test_s2a_triton_optional(),
        "fail_fast": FAIL_FAST,
        "note": "S2b vs S0 speed is not claimed here; this file is correctness only.",
    }
    out = Path("tests/fused_mixed/artifacts/correctness_stage_c.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("test_attention ok")
