"""Prompt-only lifecycle on synthetic tensors. Map frozen once; no decode Q."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.rpkv.algorithms.prompt_only import (
    PromptOnlyState,
    collect_prompt_page,
    compute_prompt_q_stat,
    freeze_prompt_k_map,
    head_weight_for_experiment,
)


def test_abs_first_gqa():
    torch.manual_seed(0)
    q = torch.randn(2, 32, 16, 128)
    stat = compute_prompt_q_stat(q, n_kv_heads=8)
    assert tuple(stat.shape) == (2, 8, 128)
    q2 = q.reshape(2, 8, 4, 16, 128)
    ref = q2.abs().mean(dim=(2, 3))
    assert torch.allclose(stat, ref)


def test_freeze_once():
    torch.manual_seed(0)
    n_l, n_h, d = 2, 8, 128
    prior = torch.rand(n_l, n_h)
    w = head_weight_for_experiment("A3", prior)
    st = PromptOnlyState()
    for _ in range(3):
        q_stat = torch.rand(n_l, n_h, d)
        k = torch.randn(1, n_h, 32, d)
        collect_prompt_page(st, q_stat, k)
    k_map = freeze_prompt_k_map(st, head_weight=w)
    assert st.k_map_frozen
    assert k_map.shape == (n_l, n_h, d)
    assert set(k_map.reshape(-1).tolist()) <= {0, 1, 2}


if __name__ == "__main__":
    test_abs_first_gqa()
    test_freeze_once()
    print("test_prompt_only ok")
