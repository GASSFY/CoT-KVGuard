"""Resume-safe result IO. Never overwrite completed sample files."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sample_path(out_dir: Path, sample_id: str) -> Path:
    safe = str(sample_id).replace("/", "_")
    return out_dir / "samples" / f"{safe}.json"


def is_done(out_dir: Path, sample_id: str) -> bool:
    p = sample_path(out_dir, sample_id)
    if not p.exists():
        return False
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return bool(obj.get("status") == "ok")
    except Exception:
        return False


def write_sample(out_dir: Path, sample_id: str, payload: dict[str, Any]) -> Path:
    ensure_dir(out_dir / "samples")
    path = sample_path(out_dir, sample_id)
    tmp = path.with_suffix(".tmp")
    payload = {**payload, "status": payload.get("status", "ok")}
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def write_summary(out_dir: Path, summary: dict[str, Any]) -> Path:
    ensure_dir(out_dir)
    path = out_dir / "summary.json"
    # summaries may be rewritten; keep previous under summary.prev.json
    if path.exists():
        prev = out_dir / "summary.prev.json"
        prev.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def append_log(out_dir: Path, line: str) -> None:
    ensure_dir(out_dir)
    with (out_dir / "run.log").open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def length_bucket_gsm8k(n_new: int, max_new: int = 256) -> str:
    """Relative-to-cap buckets for paper GSM8K (works for max_new=256 or 2048)."""
    if n_new >= max_new:
        return "hit_cap"
    half = max(1, max_new // 2)
    if n_new < half:
        return "less_half"
    return "half_to_cap"
