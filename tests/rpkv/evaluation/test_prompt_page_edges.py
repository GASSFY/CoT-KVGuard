"""Prompt length page-boundary lifecycle. Does not change quant rounding."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.rpkv.algorithms.prompt_only import sealed_page_count, unsealed_tail_tokens

EDGE_LENS = (1, 127, 128, 129, 150, 255, 256)
SINK = 32
PAGE = 128


def expect_lifecycle(prompt_len: int) -> dict:
    sealed = sealed_page_count(prompt_len, SINK, PAGE)
    tail = unsealed_tail_tokens(prompt_len, SINK, PAGE)
    # A1/A2/A3 immediate: after prefill, sealed pages are quantized once with frozen map.
    # Unsealed tail stays in the live BF16/working buffer until the next seal (unchanged).
    return {
        "prompt_len": prompt_len,
        "sink": SINK,
        "page_size": PAGE,
        "tokens_after_sink": max(0, prompt_len - SINK),
        "sealed_full_pages": sealed,
        "unsealed_tail_tokens": tail,
        "a1_immediate_after_prefill": {
            "quantize_sealed_pages_once": sealed,
            "leave_unsealed_tail_unquantized_until_seal": True,
            "map_frozen": True,
        },
        "a0_or_a1_delayed": {
            "sealed_pages_remain_bf16_until_p_cal": True,
            "note": "Map and refresh happen at t_cal=512 page boundary",
        },
    }


def test_edges():
    rows = [expect_lifecycle(n) for n in EDGE_LENS]
    # Spot checks from plan lengths
    assert expect_lifecycle(1)["sealed_full_pages"] == 0
    assert expect_lifecycle(127)["sealed_full_pages"] == 0
    assert expect_lifecycle(128)["sealed_full_pages"] == 0  # 128-32=96 < 128
    assert expect_lifecycle(129)["tokens_after_sink"] == 97
    assert expect_lifecycle(160)["sealed_full_pages"] == 1  # 160-32=128
    assert expect_lifecycle(160)["unsealed_tail_tokens"] == 0
    assert expect_lifecycle(161)["sealed_full_pages"] == 1
    assert expect_lifecycle(161)["unsealed_tail_tokens"] == 1
    assert expect_lifecycle(256)["sealed_full_pages"] == 1  # 256-32=224 -> 1 page + 96 tail
    assert expect_lifecycle(256)["unsealed_tail_tokens"] == 96
    return rows


if __name__ == "__main__":
    # include 160/161 derived checks but only report plan edge lens
    rows = test_edges()
    # recompute only EDGE_LENS for artifact
    rows = [expect_lifecycle(n) for n in EDGE_LENS]
    out = ROOT / "tests/rpkv/artifacts/prompt_page_edges.json"
    out.write_text(json.dumps({"edges": rows, "status": "pass"}, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(rows), "status": "pass"}, indent=2))
    print("test_prompt_page_edges ok")
