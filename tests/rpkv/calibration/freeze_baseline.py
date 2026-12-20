"""Snapshot sweet_271 and original artifacts. Do not regenerate the frozen prior."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from cot_kvguard.presets import sweet_271


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _git(cmd: list[str]) -> str:
    return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()


def freeze(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (ROOT / "tests/rpkv/artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = sweet_271()
    prior_path = ROOT / "artifacts/offline_head_prior.pt"
    dest_prior = out_dir / "sweet271_offline_head_prior.pt"
    shutil.copy2(prior_path, dest_prior)
    prior, meta = _load_prior(prior_path)
    payload = {
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_status": _git(["status", "--short"]),
        "sweet_271": {
            "name": cfg.name,
            "budget_tier": cfg.budget_tier,
            "kh_mode": cfg.kh_mode,
            "kc_mode": cfg.kc_mode,
            "vp_mode": cfg.vp_mode,
            "t_cal": cfg.t_cal,
            "k_target_bits": cfg.k_target_bits,
            "v_int4_tiles": cfg.v_int4_tiles,
            "k_int8_frac": cfg.k_int8_frac,
            "group_size": cfg.group_size,
        },
        "original_prior": {
            "path": str(prior_path),
            "sha256": _sha256(prior_path),
            "shape": list(prior.shape),
            "metadata": meta,
        },
        "existing_length_order_priors": {
            "n8": str(ROOT / "artifacts/prior_sample_counts/offline_head_prior_n8.pt"),
            "compare_json": str(ROOT / "results/prior_sample_count_head_compare.json"),
        },
        "note_14_11": (
            "No directory named 14/11 was found. Existing quality artifacts that "
            "will not be overwritten: results/aime2025_full.json, "
            "results/aime_smoke.json, results/prior_sample_count_head_compare.json."
        ),
        "q_cal_original": "0.35 * q_prompt + 0.65 * q_decode",
    }
    (out_dir / "baseline_freeze.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def _load_prior(path: Path):
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(artifact, dict):
        return artifact["head_prior"], artifact.get("metadata", {})
    return artifact, {}


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2, default=str)[:4000])
