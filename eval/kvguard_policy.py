"""Matched-budget policy and explicit ablation overrides."""
from dataclasses import replace
from pathlib import Path

import torch

from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.offline_prior import load_prior_artifact
from cot_kvguard.presets import sealed_248, load_sealed_prior, SEALED_PRIOR, QWEN_SEALED_PRIOR
from cot_kvguard.probe_runner import compute_wo_channel_norms


def make_kvguard(model, *, decode_q=False, head_prior=True, k_only=False, prior_path=SEALED_PRIOR, normalize_channels=True):
    """Return reusable rollout callbacks. The rollout owns per-sequence calibration state."""
    prior = (load_sealed_prior(prior_path) if Path(prior_path) in (SEALED_PRIOR, QWEN_SEALED_PRIOR)
             else load_prior_artifact(prior_path)[0])
    expected=(model.config.num_hidden_layers,model.config.num_key_value_heads)
    if prior.shape != expected or not torch.isfinite(prior).all() or prior.min() < 0 or prior.max() <= 0:
        raise ValueError("Expected a finite nonnegative prior matching model KV heads")
    norms = compute_wo_channel_norms(model)
    if norms.shape != (*expected, 128):
        raise ValueError(f"Unexpected output-projection norm shape: {norms.shape}")
    # Constant prior makes all weights one without changing global competition.
    if not head_prior:
        prior = torch.ones_like(prior)
    cfg = replace(sealed_248(),normalize_channels=normalize_channels)
    if k_only:
        cfg = replace(cfg, k_target_bits=2.953125, vp_mode="homog_int2", v_int4_tiles=0)
    quant, post, flags = make_online_policy_fns(cfg, norms, prior, use_decode_q=decode_q)
    return quant, quant, post, flags
