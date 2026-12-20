"""Trace-level bootstrap CI for ΔNLL from completed teacher-forcing samples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap_mean(xs: np.ndarray, b: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    means = []
    for _ in range(b):
        idx = rng.integers(0, n, size=n)
        means.append(float(xs[idx].mean()))
    means = np.sort(np.asarray(means))
    lo = float(means[int(0.025 * (b - 1))])
    hi = float(means[int(0.975 * (b - 1))])
    return {"n": n, "mean": float(xs.mean()), "ci95": [lo, hi], "B": b}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tf-dir", type=Path, required=True)
    parser.add_argument("--B", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    samples = sorted((args.tf_dir / "samples").glob("*.json"))
    vals = []
    for p in samples:
        obj = json.loads(p.read_text())
        vals.append(float(obj["metrics"]["overall"]["delta_nll"]))
    xs = np.asarray(vals, dtype=np.float64)
    out = {
        "tf_dir": str(args.tf_dir),
        "delta_nll_bootstrap": bootstrap_mean(xs, b=args.B, seed=args.seed),
        "per_trace_delta_nll": vals,
    }
    path = args.tf_dir / "bootstrap_delta_nll.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:2000])


if __name__ == "__main__":
    main()
