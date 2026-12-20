"""Stage C for packed GPU path: plane_driven and mask_driven vs R1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks
from tests.fused_mixed.kernels.packed_attention_triton import packed_fused_decode
from tests.fused_mixed.pack_sequence import pack_kv_pages
from tests.fused_mixed.references.sdpa_fake_quant import sdpa_fake_quant

FAIL_FAST = 0.015625


def _err(a, b):
    a, b = a.float(), b.float()
    diff = (a - b).abs()
    return {"emax": float(diff.max()), "rmse": float(diff.pow(2).mean().sqrt())}


def _case(tokens=256, seed=0):
    torch.manual_seed(seed)
    hq, hkv, d = 8, 2, 128
    q = torch.randn(1, hq, 1, d, dtype=torch.bfloat16)
    k = torch.randn(1, hkv, tokens, d, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    levels = np.zeros((hkv, d), dtype=np.int64)
    levels[:, :4] = 2
    levels[:, 4:36] = 1
    wo = torch.rand(hkv, d)
    perm, inv, wb = precompute_wo_sorted_blocks(wo.unsqueeze(0))
    return q, k, v, levels, perm[0], inv[0], wb[0], wo


def main():
    q, k, v, levels, perm, inv, wb, wo = _case()
    k_pages, v_pages, _, k_hat, v_hat = pack_kv_pages(k, v, levels, wo, perm, inv, wb)
    r1 = sdpa_fake_quant(q, k_hat, v_hat, valid_tokens=256, fp32_reference=True)
    report = {}
    for sched in ("plane_driven", "mask_driven"):
        for splits in (1, 2):
            out = packed_fused_decode(
                q.cuda(), k_pages, v_pages, v_schedule=sched, n_splits=splits, valid_tokens=256
            ).cpu()
            e = _err(out, r1)
            key = f"{sched}_splits{splits}"
            report[key] = {**e, "pass": e["emax"] < FAIL_FAST}
            assert e["emax"] < FAIL_FAST, (key, e)
    outp = ROOT / "tests/fused_mixed/artifacts/packed_gpu_correctness.json"
    outp.write_text(json.dumps({"fail_fast": FAIL_FAST, "results": report}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("test_packed_gpu ok")


if __name__ == "__main__":
    main()
