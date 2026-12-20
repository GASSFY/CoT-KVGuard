"""Stage D: lengths, GQA, partial last page, split merge, constants."""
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


FAIL_FAST = 0.015625


def _run(tokens, hq=8, hkv=2, seed=0, n_splits=1, fill="randn"):
    torch.manual_seed(seed)
    d = 128
    if fill == "zero":
        q = torch.zeros(1, hq, 1, d, dtype=torch.bfloat16)
        k = torch.zeros(1, hkv, tokens, d, dtype=torch.bfloat16)
        v = torch.zeros(1, hkv, tokens, d, dtype=torch.bfloat16)
    elif fill == "const":
        q = torch.full((1, hq, 1, d), 0.25, dtype=torch.bfloat16)
        k = torch.full((1, hkv, tokens, d), 0.5, dtype=torch.bfloat16)
        v = torch.full((1, hkv, tokens, d), -0.25, dtype=torch.bfloat16)
    else:
        q = torch.randn(1, hq, 1, d, dtype=torch.bfloat16)
        k = torch.randn(1, hkv, tokens, d, dtype=torch.bfloat16)
        v = torch.randn(1, hkv, tokens, d, dtype=torch.bfloat16)
    levels = np.zeros((hkv, d), dtype=np.int64)
    levels[:, :2] = 2
    levels[:, 2:34] = 1
    wo = torch.rand(hkv, d)
    perm, inv, wb = precompute_wo_sorted_blocks(wo.unsqueeze(0))
    k_pages, v_pages, _, k_hat, v_hat = pack_kv_pages(k, v, levels, wo, perm[0], inv[0], wb[0])
    r1 = sdpa_fake_quant(q, k_hat, v_hat, valid_tokens=tokens, fp32_reference=True)
    if n_splits == 1:
        out = fused_decode_single_torch(q, k_pages, v_pages, valid_tokens=tokens)
    else:
        out = fused_decode_split_torch(q, k_pages, v_pages, n_splits=n_splits, valid_tokens=tokens)
    emax = float((out.float() - r1.float()).abs().max())
    return emax


def test_token_lengths():
    for t in (1, 31, 32, 33, 127, 128, 129):
        emax = _run(t, seed=t)
        assert emax < FAIL_FAST, (t, emax)


def test_gqa_and_splits():
    e = _run(256, hq=8, hkv=2, seed=9, n_splits=2)
    assert e < FAIL_FAST, e
    e = _run(384, hq=4, hkv=1, seed=10, n_splits=3)
    assert e < FAIL_FAST, e


def test_zero_and_const():
    assert _run(128, fill="zero", seed=1) < FAIL_FAST
    assert _run(96, fill="const", seed=1) < FAIL_FAST


if __name__ == "__main__":
    test_token_lengths()
    test_gqa_and_splits()
    test_zero_and_const()
    print("test_edges ok")
