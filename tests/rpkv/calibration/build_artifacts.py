"""Build N=8 length_order Raw/EB priors from existing per-trace masses.

Does not re-run long calibration. The physical prior definition is unchanged:
the masses in results/prior_sample_count_head_compare.json were measured with
the original long-range attention mass (q start 1280, stride 16, distance 1024,
sink 32, max_cal_len 8192).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from tests.rpkv.algorithms.eb_prior import empirical_bayes_head_prior
from tests.rpkv.algorithms.maps import build_k_level_map_rpkv, head_weight_rpkv, head_weight_sweet
from tests.rpkv.evaluation.stability import (
    hamming_distance,
    head_average_bit,
    layer_bit_variance,
    leave_one_out,
    map_jaccard,
    prior_mae,
    spearman,
)


SRC_JSON = ROOT / "results/prior_sample_count_head_compare.json"
OUT = ROOT / "tests/rpkv/artifacts"


def load_per_trace() -> tuple[torch.Tensor, dict]:
    payload = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    mass = torch.tensor(payload["per_trace_masses"], dtype=torch.float32)
    return mass, payload


def nested_raw_priors(mass: torch.Tensor, counts=(2, 4, 8, 16)) -> dict[int, torch.Tensor]:
    return {n: mass[:n].mean(dim=0) for n in counts if n <= mass.shape[0]}


def synthetic_q_k(n_l: int, n_h: int, d: int = 128, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q = torch.rand((n_l, n_h, d), generator=g)
    kr = 0.5 + torch.rand((n_l, n_h, d), generator=g)
    return q, kr


def build(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    mass, src = load_per_trace()
    if src.get("selection") != "length_order":
        raise RuntimeError("source masses were not collected with length_order")
    ids8 = src["calibration_ids"]["8"]
    if len(ids8) != 8:
        raise RuntimeError(f"expected 8 traces, got {len(ids8)}")
    mass8 = mass[:8]
    raw = mass8.mean(dim=0)
    eb_prior, eb_weight, shrinkage = empirical_bayes_head_prior(mass8)
    torch.save(mass8.cpu(), out_dir / "per_trace_head_mass.pt")
    torch.save({"head_prior": raw.cpu(), "weight": head_weight_rpkv(raw).cpu(), "kind": "raw_n8"}, out_dir / "raw_prior_n8.pt")
    torch.save(
        {"head_prior": eb_prior.cpu(), "weight": eb_weight.cpu(), "shrinkage": shrinkage.cpu(), "kind": "eb_n8"},
        out_dir / "eb_prior_n8.pt",
    )
    manifest = {
        "dataset": "s1K-1.1",
        "selection": "length_order",
        "min_response_tokens": src["min_resp_tokens"],
        "max_response_tokens": src["max_resp_tokens"],
        "num_samples": 8,
        "shuffle": False,
        "max_cal_len": src["max_cal_len"],
        "query_sampling_interval": 16,
        "long_range_distance": 1024,
        "seed": src["seed"],
        "trace_ids": ids8,
        "trace_meta": src["trace_meta"][:8],
        "model": src["model"],
        "model_revision": "local-hf-cache DeepSeek-R1-Distill-Llama-8B",
        "source_json": str(SRC_JSON),
        "sink": src["sink"],
        "note": "Per-trace masses reused from the frozen length_order run; not regenerated.",
    }
    (out_dir / "calibration_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    n_l, n_h = raw.shape
    q_abs, k_range = synthetic_q_k(n_l, n_h)
    map_raw = build_k_level_map_rpkv(q_abs, k_range, head_weight_rpkv(raw))
    map_eb = build_k_level_map_rpkv(q_abs, k_range, eb_weight)
    nested = nested_raw_priors(mass)

    def _builder_raw(keep):
        prior = keep.mean(dim=0)
        return prior, build_k_level_map_rpkv(q_abs, k_range, head_weight_rpkv(prior))

    def _builder_eb(keep):
        prior, weight, _ = empirical_bayes_head_prior(keep)
        return prior, build_k_level_map_rpkv(q_abs, k_range, weight)

    loo_raw = leave_one_out(mass8, _builder_raw)
    loo_eb = leave_one_out(mass8, _builder_eb)
    nested_cmp = {}
    for n, prior in nested.items():
        nested_cmp[str(n)] = {
            "vs_n8_raw_spearman": spearman(prior.numpy(), raw.numpy()),
            "vs_n8_raw_mae": prior_mae(prior, raw),
        }
    report = {
        "manifest": manifest,
        "raw_vs_eb": {
            "prior_spearman": spearman(raw.numpy(), eb_prior.numpy()),
            "prior_mae": prior_mae(raw, eb_prior),
            "int8_jaccard": map_jaccard(map_raw, map_eb, 2),
            "int4_jaccard": map_jaccard(map_raw, map_eb, 1),
            "hamming": hamming_distance(map_raw, map_eb),
            "shrinkage_mean": float(shrinkage.mean()),
            "shrinkage_min": float(shrinkage.min()),
            "shrinkage_max": float(shrinkage.max()),
        },
        "loo_raw": {k: v for k, v in loo_raw.items() if k != "pairs"},
        "loo_eb": {k: v for k, v in loo_eb.items() if k != "pairs"},
        "loo_eb_minus_raw_int8_jaccard": loo_eb["mean_int8_jaccard"] - loo_raw["mean_int8_jaccard"],
        "loo_eb_minus_raw_hamming": loo_raw["mean_hamming"] - loo_eb["mean_hamming"],
        "nested": nested_cmp,
        "layer_bit_var_raw": layer_bit_variance(map_raw).tolist(),
        "head_avg_bit_raw_mean": float(head_average_bit(map_raw).mean()),
        "head_avg_bit_eb_mean": float(head_average_bit(map_eb).mean()),
        "sweet_weight_vs_rpkv_on_raw": {
            "note": "A0/A1 use floor+sqrt; A2/A3 use sqrt only, on the same raw N=8 prior.",
            "sweet_vs_rpkv_int8_jaccard": map_jaccard(
                build_k_level_map_rpkv(q_abs, k_range, head_weight_sweet(raw)),
                map_raw,
                2,
            ),
        },
    }
    loo_raw["pairs"] = loo_raw["pairs"]
    (out_dir / "prior_stability.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=2)[:5000])
