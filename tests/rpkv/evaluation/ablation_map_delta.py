"""Synthetic Map deltas for ablation gates. Labels forbid misinterpretation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.rpkv.algorithms.maps import build_k_level_map_rpkv
from tests.rpkv.algorithms.policies import INTERPRETATION, experiment_specs, load_prior
from tests.rpkv.algorithms.prompt_only import head_weight_for_experiment
from tests.rpkv.evaluation.stability import hamming_distance, map_jaccard


def main():
    specs = experiment_specs()
    g = torch.Generator().manual_seed(0)
    # Use A0 prior shape
    prior0 = load_prior("sweet271_offline_head_prior.pt")
    n_l, n_h = prior0.shape
    d = 128
    q_abs = torch.rand((n_l, n_h, d), generator=g)
    k_range = 0.5 + torch.rand((n_l, n_h, d), generator=g)

    maps = {}
    for exp_id, spec in specs.items():
        prior = load_prior(spec["offline_prior"])
        wid = exp_id if exp_id != "A1-delayed-prompt-range" else "A1-delayed"
        w = head_weight_for_experiment(wid, prior)
        maps[exp_id] = build_k_level_map_rpkv(q_abs, k_range, w)

    pairs = [
        ("A0", "A1-delayed", "A0_vs_A1-delayed"),
        ("A1-delayed", "A1", "A1-delayed_vs_A1"),
        ("A1", "A2-floor", "A1_vs_A2-floor"),
        ("A2-floor", "A2", "A2-floor_vs_A2"),
        ("A2", "A3", "A2_vs_A3"),
        ("A1-delayed", "A1-delayed-prompt-range", "A1-delayed_vs_A1-delayed-prompt-range"),
    ]
    report = {"pairs": [], "interpretation": INTERPRETATION}
    for a, b, key in pairs:
        ma, mb = maps[a], maps[b]
        report["pairs"].append({
            "pair": [a, b],
            "label": key,
            "allowed_reading": INTERPRETATION[key],
            "int8_jaccard": map_jaccard(ma, mb, 2),
            "int4_jaccard": map_jaccard(ma, mb, 1),
            "hamming": hamming_distance(ma, mb),
            "identical_map": bool((ma == mb).all()),
        })
    # A0 and A1-delayed should share prior+weight so maps identical under same q/kr
    assert report["pairs"][0]["identical_map"], "A0 vs A1-delayed should share map under fixed q/kr"
    # A1-delayed and A1-delayed-prompt-range also same prior/weight
    assert report["pairs"][-1]["identical_map"]
    out = ROOT / "tests/rpkv/artifacts/ablation_map_delta.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:4000])
    print("ablation_map_delta ok")


if __name__ == "__main__":
    main()
