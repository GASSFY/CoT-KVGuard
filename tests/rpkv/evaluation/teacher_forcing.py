"""Held-out teacher-forcing protocol. Do not overlap calibration traces.

This script is the Day-3 entry point. It records KL / ΔNLL / residual MSE
against a frozen non-quantized reference. It does not change the quantizer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


CALIB_IDS = {
    "s1k_calib_0", "s1k_calib_3", "s1k_calib_4", "s1k_calib_6",
    "s1k_calib_7", "s1k_calib_8", "s1k_calib_9", "s1k_calib_12",
}


def select_heldout_ids(all_ids: list[str], n: int = 24) -> list[str]:
    held = [i for i in all_ids if i not in CALIB_IDS]
    if len(held) < n:
        raise RuntimeError(f"only {len(held)} held-out traces, need {n}")
    return held[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--source", type=Path, default=Path("results/prior_sample_count_head_compare.json"))
    args = parser.parse_args()
    src = json.loads(args.source.read_text(encoding="utf-8"))
    all_ids = [row["id"] for row in src["trace_meta"]]
    held = select_heldout_ids(all_ids, args.n)
    payload = {
        "heldout_ids": held,
        "calibration_ids": sorted(CALIB_IDS),
        "overlap": sorted(set(held) & CALIB_IDS),
        "metrics": ["attention_kl", "logit_kl", "delta_nll", "residual_mse", "long_range_query_kl"],
        "status": "planned" if args.dry_run else "needs_model_run",
    }
    out = Path("tests/rpkv/artifacts/heldout_teacher_forcing_plan.json")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not args.dry_run:
        raise SystemExit("Full teacher-forcing is not launched from this stub. Re-run with --dry-run or wire model rollout.")


if __name__ == "__main__":
    main()
