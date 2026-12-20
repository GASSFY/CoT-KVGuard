"""Reliability-aware head prior via Empirical Bayes shrinkage."""
from __future__ import annotations

import torch


def empirical_bayes_head_prior(
    trace_mass: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    trace_mass: [N, L, H]

    Returns:
        prior: [L, H]
        weight: [L, H]
        shrinkage: [L, H]
    """
    x = trace_mass.float()
    if x.ndim != 3:
        raise ValueError("trace_mass must be [N, L, H]")
    n, _, _ = x.shape
    if n < 2:
        raise ValueError("Empirical Bayes shrinkage needs N >= 2")

    mu = x.mean(dim=0)
    var = x.var(dim=0, unbiased=True)
    mu0 = mu.mean(dim=-1, keepdim=True)
    observed_between = mu.var(dim=-1, unbiased=False, keepdim=True)
    sampling_noise = var.mean(dim=-1, keepdim=True) / n
    tau2 = (observed_between - sampling_noise).clamp_min(0.0)
    shrinkage = tau2 / (tau2 + var / n + eps)
    prior = (mu0 + shrinkage * (mu - mu0)).clamp_min(0.0)
    prior_norm = prior / (prior.mean() + eps)
    weight = torch.sqrt(prior_norm.clamp_min(0.0))
    return prior, weight, shrinkage
