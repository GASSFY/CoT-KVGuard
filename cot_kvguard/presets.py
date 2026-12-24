"""Shared policy for accuracy and packed inference, excluding sink and metadata."""
from pathlib import Path

from .cot_kvguard import CoTKVGuardConfig
from .offline_prior import load_prior_artifact

SEALED_PRIOR = Path("results/freeze/sealed.pt")
QWEN_SEALED_PRIOR = Path("results/freeze/qwen_sealed.pt")
LONG_RANGE_CONTROL = Path("artifacts/offline_head_prior.pt")


def sealed_248() -> CoTKVGuardConfig:
    return CoTKVGuardConfig(name="CoT-KVGuard-all-sealed-2.48", budget_tier="iso_248")


def load_sealed_prior(path=SEALED_PRIOR):
    prior, meta = load_prior_artifact(path)
    qwen = Path(path) == QWEN_SEALED_PRIOR
    model = "deepseek-ai/DeepSeek-R1-Distill-" + ("Qwen-7B" if qwen else "Llama-8B")
    shape = (28, 4) if qwen else (32, 8)
    if meta.get("kind") != "all_sealed" or meta.get("model") != model or prior.shape != shape:
        raise ValueError(f"Expected all-sealed prior for {model} at {path}")
    if not prior.isfinite().all() or prior.min() < 0 or prior.max() <= 0:
        raise ValueError(f"Invalid head weights at {path}")
    return prior
