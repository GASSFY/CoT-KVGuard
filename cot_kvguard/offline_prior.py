"""Configuration, dataset loading, and artifact I/O for offline head priors."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch


def load_calibration_traces(config: dict[str, Any]) -> list[dict[str, str]]:
    """Load and deterministically sample ``prompt``/``response`` calibration traces.

    ``config`` accepts either ``{"type": "hf", "path": ..., "split": ...}``
    or ``{"type": "jsonl", "path": ...}``. Field names can be overridden for
    datasets whose schema is not ``prompt``/``response``.
    """
    source_type = config.get("type", "hf")
    prompt_field = config.get("prompt_field", "prompt")
    if "response_fields" in config:
        response_fields = list(config["response_fields"])
    else:
        response_fields = [config.get("response_field", "response")]

    if source_type in {"json", "jsonl"}:
        path = Path(config["path"])
        if source_type == "jsonl" or path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            rows = json.loads(path.read_text(encoding="utf-8"))
    elif source_type == "hf":
        from datasets import load_dataset

        dataset = load_dataset(
            config["path"],
            name=config.get("name"),
            split=config.get("split", "train"),
            revision=config.get("revision"),
            token=config.get("token"),
        )
        rows = [dict(row) for row in dataset]
    else:
        raise ValueError(f"Unsupported calibration source type: {source_type}")

    normalized = []
    for index, row in enumerate(rows):
        prompt = row.get(prompt_field)
        parts = [str(row[name]).strip() for name in response_fields if row.get(name) is not None and str(row.get(name)).strip()]
        if prompt is None or not parts:
            continue
        response = "\n</think>\n".join(parts) if len(parts) > 1 else parts[0]
        normalized.append({"id": str(row.get(config.get("id_field", "id"), index)),
                           "prompt": str(prompt), "response": response})

    seed = int(config.get("seed", 0))
    rng = random.Random(seed)
    rng.shuffle(normalized)
    limit = config.get("num_samples")
    if limit is not None:
        normalized = normalized[: int(limit)]
    if not normalized:
        raise ValueError("No usable calibration traces were found")
    return normalized


def load_prior_artifact(path: str | Path) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load a prior artifact, accepting both the old tensor-only format and the new format."""
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(artifact, torch.Tensor):
        return artifact, {}
    if isinstance(artifact, dict):
        prior = artifact.get("head_prior", artifact.get("offline_head_prior"))
        if isinstance(prior, torch.Tensor):
            return prior, artifact.get("metadata", {})
    raise TypeError(f"Expected a tensor or artifact with head_prior at {path}")
