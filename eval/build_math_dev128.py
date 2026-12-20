"""Freeze the nested MATH-Dev128 manifest from the local hendrycks_math train split."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from cot_kvguard.bench_datasets import MATH_DEV128_META_PATH, MATH_DEV128_PATH, last_boxed
from cot_kvguard.models import DEEPSEEK_R1_DISTILL_LLAMA_8B

SOURCE = "EleutherAI/hendrycks_math"
SPLIT = "train"
MASTER_SEED = 0

SUBJECTS = (
    "algebra",
    "intermediate_algebra",
    "number_theory",
    "counting_and_probability",
    "precalculus",
    "geometry",
    "prealgebra",
)

# Dev32 cell counts. Dev64 is twice these counts and Dev128 is four times.
DEV32_CELLS: dict[tuple[str, int], int] = {
    ("algebra", 3): 1,
    ("algebra", 4): 2,
    ("algebra", 5): 2,
    ("intermediate_algebra", 3): 1,
    ("intermediate_algebra", 4): 2,
    ("intermediate_algebra", 5): 2,
    ("number_theory", 3): 1,
    ("number_theory", 4): 2,
    ("number_theory", 5): 2,
    ("counting_and_probability", 3): 1,
    ("counting_and_probability", 4): 2,
    ("counting_and_probability", 5): 2,
    ("precalculus", 3): 1,
    ("precalculus", 4): 2,
    ("precalculus", 5): 1,
    ("geometry", 4): 2,
    ("geometry", 5): 2,
    ("prealgebra", 3): 1,
    ("prealgebra", 4): 2,
    ("prealgebra", 5): 1,
}

FIGURE_CUES = (
    "shown below",
    "in the figure",
    "in the diagram",
    "the figure",
    "the diagram",
    "as shown",
)


def _problem_depends_on_figure(problem: str) -> bool:
    if "[asy]" in problem or "\\begin{asy}" in problem:
        return True
    lowered = problem.lower()
    return any(cue in lowered for cue in FIGURE_CUES)


def _cell_key(subject: str, level: int, problem: str) -> str:
    return hashlib.sha256(f"{MASTER_SEED}|{subject}|{level}|{problem}".encode()).hexdigest()


def _item_seed(item_id: str) -> int:
    digest = hashlib.sha256(f"item-seed|{MASTER_SEED}|{item_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _parse_level(raw: str) -> int | None:
    text = str(raw).strip()
    if not text.startswith("Level "):
        return None
    try:
        return int(text.split()[-1])
    except ValueError:
        return None


def build_items() -> tuple[list[dict], dict]:
    from datasets import load_dataset

    pool: dict[tuple[str, int], list[dict]] = {key: [] for key in DEV32_CELLS}
    stats: Counter[str] = Counter()
    seen_problems: set[str] = set()

    for subject in SUBJECTS:
        rows = load_dataset(SOURCE, subject, split=SPLIT)
        for index, row in enumerate(rows):
            stats["rows"] += 1
            problem = str(row["problem"])
            stripped = problem.strip()
            level = _parse_level(row["level"])
            if level not in (3, 4, 5):
                stats["drop_level"] += 1
                continue
            if _problem_depends_on_figure(problem):
                stats["drop_figure"] += 1
                continue
            if stripped in seen_problems:
                stats["drop_duplicate"] += 1
                continue
            gold = last_boxed(str(row["solution"]))
            if gold is None or not str(gold).strip():
                stats["drop_no_boxed"] += 1
                continue
            seen_problems.add(stripped)
            cell = (subject, level)
            if cell not in pool:
                stats["drop_unallocated_cell"] += 1
                continue
            pool[cell].append(
                {
                    "subject": subject,
                    "level": level,
                    "type": row.get("type"),
                    "source_index": index,
                    "problem": problem,
                    "gold": str(gold).strip(),
                    "_sort": _cell_key(subject, level, stripped),
                }
            )
            stats["eligible"] += 1

    subject_order = {name: pos for pos, name in enumerate(SUBJECTS)}
    selected: list[dict] = []
    cell_report: dict[str, dict] = {}
    for (subject, level), need32 in DEV32_CELLS.items():
        need128 = need32 * 4
        candidates = sorted(pool[(subject, level)], key=lambda item: item["_sort"])
        if len(candidates) < need128:
            raise RuntimeError(
                f"{subject} level {level} has {len(candidates)} eligible items, need {need128}"
            )
        for offset, item in enumerate(candidates[:need128]):
            item_id = f"train/{subject}/{item['source_index']}"
            selected.append(
                {
                    "id": item_id,
                    "subject": subject,
                    "level": level,
                    "type": item["type"],
                    "nest_rank": offset % 4,
                    "item_seed": _item_seed(item_id),
                    "source_index": item["source_index"],
                    "source": SOURCE,
                    "split": SPLIT,
                    "problem": item["problem"],
                    "gold": item["gold"],
                }
            )
        cell_report[f"{subject}/L{level}"] = {
            "eligible": len(candidates),
            "dev32": need32,
            "dev128": need128,
        }

    selected.sort(key=lambda item: (item["nest_rank"], subject_order[item["subject"]], item["level"], item["id"]))
    _validate(selected)
    meta = {
        "name": "MATH-Dev128",
        "source": SOURCE,
        "split": SPLIT,
        "master_seed": MASTER_SEED,
        "model": DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id,
        "n": len(selected),
        "filter": {
            "levels": [3, 4, 5],
            "drop_problem_asy": True,
            "figure_cues": list(FIGURE_CUES),
            "require_boxed_gold": True,
            "dedupe_stripped_problem": True,
            "geometry_level3": 0,
        },
        "generation": {
            "temperature": 0.6,
            "top_p": 0.95,
            "dtype": "bfloat16",
            "max_new_tokens_initial": 4096,
            "protocol_frozen": False,
        },
        "stats": dict(stats),
        "cells": cell_report,
    }
    return selected, meta


def _validate(items: list[dict]) -> None:
    if len(items) != 128:
        raise RuntimeError(f"expected 128 items, got {len(items)}")
    if len({item["id"] for item in items}) != 128:
        raise RuntimeError("duplicate ids in MATH-Dev128")
    if len({item["problem"].strip() for item in items}) != 128:
        raise RuntimeError("duplicate problems in MATH-Dev128")
    by_rank = Counter(item["nest_rank"] for item in items)
    if dict(by_rank) != {0: 32, 1: 32, 2: 32, 3: 32}:
        raise RuntimeError(f"nest ranks are unbalanced: {dict(by_rank)}")
    dev32 = [item for item in items if item["nest_rank"] == 0]
    dev64 = [item for item in items if item["nest_rank"] <= 1]
    for subset, expected in (
        (dev32, {3: 6, 4: 14, 5: 12}),
        (dev64, {3: 12, 4: 28, 5: 24}),
        (items, {3: 24, 4: 56, 5: 48}),
    ):
        got = dict(Counter(item["level"] for item in subset))
        if got != expected:
            raise RuntimeError(f"level counts {got} != {expected}")
    subject_expected = {
        "algebra": 20,
        "intermediate_algebra": 20,
        "number_theory": 20,
        "counting_and_probability": 20,
        "precalculus": 16,
        "geometry": 16,
        "prealgebra": 16,
    }
    got_subjects = dict(Counter(item["subject"] for item in items))
    if got_subjects != subject_expected:
        raise RuntimeError(f"subject counts {got_subjects} != {subject_expected}")
    if any(item["subject"] == "geometry" and item["level"] == 3 for item in items):
        raise RuntimeError("geometry level 3 leaked into the manifest")
    if any(_problem_depends_on_figure(item["problem"]) for item in items):
        raise RuntimeError("figure-dependent problem leaked into the manifest")
    if items[:32] != dev32:
        raise RuntimeError("file prefix is not Dev32")


def main() -> None:
    items, meta = build_items()
    MATH_DEV128_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MATH_DEV128_PATH.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    MATH_DEV128_META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(items)} items to {MATH_DEV128_PATH}")
    print(f"eligible={meta['stats'].get('eligible')} figure_drop={meta['stats'].get('drop_figure')} no_boxed={meta['stats'].get('drop_no_boxed')}")


if __name__ == "__main__":
    main()
