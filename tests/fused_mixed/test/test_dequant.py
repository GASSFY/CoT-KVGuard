"""Stage B: packed codes/scale/min match the original fake-quant outputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks, quantize_k_by_level_map, quantize_v_tile32
from cot_kvguard.kernels.runtime import kernel_backend
from tests.fused_mixed.contracts import (
    quantize_k_by_level_map_codes,
    quantize_v_tile32_codes,
)
from tests.fused_mixed.layout.k_permutation import build_k_permutation
from tests.fused_mixed.layout.k_segment_pack import pack_k_segments, unpack_k_segments
from tests.fused_mixed.layout.v_plane_pack import pack_v_planes, unpack_v_planes


def test_k_codes_match_fake_quant():
    torch.manual_seed(1)
    k = torch.randn(1, 8, 128, 128, dtype=torch.bfloat16)
    levels = np.zeros((8, 128), dtype=np.int64)
    levels[:, :3] = 2
    levels[:, 3:40] = 1
    with kernel_backend("torch"):
        ref = quantize_k_by_level_map(k, levels, 32)
    got = quantize_k_by_level_map_codes(k, levels, 32)
    assert torch.equal(got["dequant"], ref)
    perm = build_k_permutation(levels)
    page = pack_k_segments(got["codes"], got["minimum"], got["scale"], perm, group_size=32)
    unpacked = unpack_k_segments(page, dtype=torch.bfloat16)
    assert torch.equal(unpacked, ref)


def test_v_codes_match_write_payload():
    torch.manual_seed(2)
    v = torch.randn(1, 4, 128, 128, dtype=torch.bfloat16)
    wo = torch.rand(4, 128)
    perm, inv, wb = precompute_wo_sorted_blocks(wo.unsqueeze(0))
    with kernel_backend("torch"):
        ref = quantize_v_tile32(
            v, wo, perm[0], inv[0], wb[0], vp_mode="write_payload", n_int4_tiles=4
        )
    got = quantize_v_tile32_codes(v, wo, perm[0], inv[0], wb[0], n_int4_tiles=4)
    assert torch.equal(got["dequant"], ref)
    page = pack_v_planes(
        got["codes_sorted"], got["minimum_sorted"], got["scale_sorted"],
        got["mask_u16"], perm[0], inv[0], n_int4_tiles=4,
    )
    unpacked = unpack_v_planes(page, dtype=torch.bfloat16)
    assert torch.equal(unpacked, ref)
    assert int((got["tile_mask"].sum(dim=-1) == 4).all())


if __name__ == "__main__":
    test_k_codes_match_fake_quant()
    test_v_codes_match_write_payload()
    print("test_dequant ok")
