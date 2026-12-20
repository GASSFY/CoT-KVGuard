"""Prior / Map stability metrics. Spearman alone is not enough."""
from __future__ import annotations

import numpy as np
import torch


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def prior_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean())


def map_jaccard(map_a: np.ndarray, map_b: np.ndarray, level: int) -> float:
    a = set(np.flatnonzero(map_a.reshape(-1) == level).tolist())
    b = set(np.flatnonzero(map_b.reshape(-1) == level).tolist())
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def hamming_distance(map_a: np.ndarray, map_b: np.ndarray) -> int:
    return int((map_a.reshape(-1) != map_b.reshape(-1)).sum())


def layer_bit_variance(levels: np.ndarray) -> np.ndarray:
    bits = np.where(levels == 2, 8.0, np.where(levels == 1, 4.0, 2.0))
    return bits.mean(axis=-1).var(axis=-1)


def head_average_bit(levels: np.ndarray) -> np.ndarray:
    bits = np.where(levels == 2, 8.0, np.where(levels == 1, 4.0, 2.0))
    return bits.mean(axis=-1)


def leave_one_out(
    trace_mass: torch.Tensor,
    builder,
) -> dict:
    """``builder(mass_without_i) -> (prior, levels)``. ``trace_mass`` is ``[N, L, H]``."""
    n = trace_mass.shape[0]
    priors = []
    maps = []
    for i in range(n):
        keep = torch.cat([trace_mass[:i], trace_mass[i + 1 :]], dim=0)
        prior, levels = builder(keep)
        priors.append(prior)
        maps.append(levels)
    reports = []
    for i in range(n):
        for j in range(i + 1, n):
            reports.append(
                {
                    "pair": (i, j),
                    "prior_spearman": spearman(priors[i].numpy(), priors[j].numpy()),
                    "prior_mae": prior_mae(priors[i], priors[j]),
                    "int8_jaccard": map_jaccard(maps[i], maps[j], 2),
                    "int4_jaccard": map_jaccard(maps[i], maps[j], 1),
                    "hamming": hamming_distance(maps[i], maps[j]),
                }
            )
    def _mean(key):
        vals = [r[key] for r in reports]
        return float(np.nanmean(vals))
    return {
        "n": n,
        "mean_prior_spearman": _mean("prior_spearman"),
        "mean_prior_mae": _mean("prior_mae"),
        "mean_int8_jaccard": _mean("int8_jaccard"),
        "mean_int4_jaccard": _mean("int4_jaccard"),
        "mean_hamming": _mean("hamming"),
        "pairs": reports,
    }
