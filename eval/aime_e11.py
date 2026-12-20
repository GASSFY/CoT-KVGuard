"""AIME60 E11, using the frozen sweet_271 policy at matched data bits."""

from dataclasses import replace
from pathlib import Path

import torch

from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.offline_prior import load_prior_artifact
from cot_kvguard.presets import sweet_271
from cot_kvguard.probe_runner import compute_wo_channel_norms


def e11_config():
    # Four INT4 V tiles give 2.5 bits. The remaining K budget is 2.453125.
    return replace(sweet_271(), name="E11-248", budget_tier="iso_248", k_target_bits=2.453125)


def make_e11(model, *, decode_q=True, head_prior=True, k_only=False, prior_path=None, normalize_channels=True):
    """Return reusable rollout callbacks. The rollout owns per-sequence calibration state."""
    prior, _ = load_prior_artifact(prior_path or Path(__file__).resolve().parents[1] / "artifacts" / "offline_head_prior.pt")
    expected=(model.config.num_hidden_layers,model.config.num_key_value_heads)
    if prior.shape != expected or not torch.isfinite(prior).all() or prior.min() < 0 or prior.max() <= 0:
        raise ValueError("Expected a finite nonnegative prior matching model KV heads")
    norms = compute_wo_channel_norms(model)
    if norms.shape != (*expected, 128):
        raise ValueError(f"Unexpected E11 output-projection norm shape: {norms.shape}")
    # Constant prior makes all weights one without changing global competition.
    if not head_prior:
        prior = torch.ones_like(prior)
    cfg = replace(e11_config(),normalize_channels=normalize_channels)
    if k_only:
        cfg = replace(cfg, k_target_bits=2.953125, vp_mode="homog_int2", v_int4_tiles=0)
    quant, post, flags = make_online_policy_fns(cfg, norms, prior, use_decode_q=decode_q)
    return quant, quant, post, flags
