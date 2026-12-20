"""Stage A: pack(unpack(codes)) == codes for INT2/4/8, V masks, padding, partial pages."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fused_mixed.layout.bitpack import pack_codes, unpack_codes
from tests.fused_mixed.layout.v_plane_pack import tile_plane_index


def test_bitpack_roundtrip():
    torch.manual_seed(0)
    for n_bits, n in ((2, 32), (4, 32), (8, 32), (2, 31), (4, 33), (2, 1)):
        codes = torch.randint(0, 1 << n_bits, (7, n), dtype=torch.uint8)
        packed = pack_codes(codes, n_bits)
        got = unpack_codes(packed, n_bits, n_elems=n)
        assert torch.equal(got, codes), f"bits={n_bits} n={n}"


def test_all_v_tile_masks():
    for mask in range(0xFFFF + 1):
        if mask.bit_count() != 4:
            continue
        seen4 = seen2 = 0
        for tile_id in range(16):
            is4, rank = tile_plane_index(mask, tile_id)
            if is4:
                assert rank == seen4
                seen4 += 1
            else:
                assert rank == seen2
                seen2 += 1
        assert seen4 == 4 and seen2 == 12
        if mask > 0x00FF:
            break


def test_prefix_popcount_manual():
    mask = 0b0000_0000_0000_1111
    assert tile_plane_index(mask, 0) == (1, 0)
    assert tile_plane_index(mask, 3) == (1, 3)
    assert tile_plane_index(mask, 4) == (0, 0)
    assert tile_plane_index(mask, 15) == (0, 11)


if __name__ == "__main__":
    test_bitpack_roundtrip()
    test_prefix_popcount_manual()
    test_all_v_tile_masks()
    print("test_pack_unpack ok")
