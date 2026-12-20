"""Numerical gate for incremental KV storage changes.

The gate compares packed round-trips with the existing fake-quant reference. It
is intentionally independent of model generation so it can run after every
kernel/layout change in seconds.
"""
from __future__ import annotations

import argparse
import json
import torch

from cot_kvguard.quant_ops import (
    fake_quant_last_dim,
    pack_affine_last_dim,
    unpack_affine_last_dim,
)
from cot_kvguard.packed_cache import pack_page, packed_sdpa, pack_k_time_page, unpack_k_time_page
from cot_kvguard.quant_ops import quantize_k_time_grouped
from cot_kvguard.kernels.packed_decode import fused_decode
import torch.nn.functional as F


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default="results/precision_gate.json")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rows = []
    for bits in (2, 4, 8):
        x = torch.randn(2, 8, 64, 128, device=args.device, dtype=torch.bfloat16)
        ref = fake_quant_last_dim(x, bits, 32)
        packed, mn, scale, shape = pack_affine_last_dim(x, bits, 32)
        got = unpack_affine_last_dim(packed, mn, scale, shape, bits, 32, x.dtype)
        err = (got.float() - ref.float()).abs()
        rows.append({"bits": bits, "max_abs": float(err.max()), "mean_abs": float(err.mean()),
                     "packed_bytes": int(packed.numel()), "reference_elements": int(x.numel())})
        k_ref = quantize_k_time_grouped(x, bits, 32)
        k_page = pack_k_time_page(x, bits, 32)
        k_err = (unpack_k_time_page(k_page).float() - k_ref.float()).abs()
        rows[-1]["k_time_max_abs"] = float(k_err.max())
        page = pack_page(x, bits, 32)
        page_err = (page.decode().float() - ref.float()).abs()
        rows[-1]["page_max_abs"] = float(page_err.max())
        rows[-1]["page_storage_bytes"] = page.nbytes
        page_x = x[:1, :, :8, :]
        q = torch.randn(1, 32, 1, 128, device=args.device, dtype=torch.bfloat16)
        kq = fake_quant_last_dim(page_x, bits, 32)
        vq = fake_quant_last_dim(page_x, bits, 32)
        ref_attn = F.scaled_dot_product_attention(q, kq, vq, is_causal=False, enable_gqa=True)
        got_attn = packed_sdpa(q, pack_page(page_x, bits, 32), pack_page(page_x, bits, 32))
        ae = (got_attn.float() - ref_attn.float()).abs()
        rows[-1]["attention_max_abs"] = float(ae.max())
        if bits in (2, 4) and torch.cuda.is_available():
            q1 = torch.randn(1, 32, 1, 128, device=args.device, dtype=torch.bfloat16)
            fused = fused_decode(q1, pack_page(page_x, bits, 32), pack_page(page_x, bits, 32))
            ref1 = F.scaled_dot_product_attention(q1, kq, vq, enable_gqa=True).squeeze(-2)
            fe = (fused.float() - ref1.float()).abs()
            rows[-1]["fused_max_abs"] = float(fe.max())
    result = {"seed": args.seed, "device": args.device, "rows": rows,
              # Fused accumulation is FP32 but the public output is BF16;
              # 1e-2 is below one BF16 ulp at the tested output magnitudes.
              "pass": all(r["max_abs"] <= 2e-3 and r.get("fused_max_abs", 0.0) <= 1e-2 for r in rows)}
    print(json.dumps(result, indent=2))
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    if not result["pass"]:
        raise SystemExit("precision gate failed")


if __name__ == "__main__":
    main()
