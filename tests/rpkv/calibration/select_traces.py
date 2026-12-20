"""KV-try length_order selection. Do not silently drop below the requested N."""
from __future__ import annotations

from typing import Any


def _build_response(row: dict) -> str:
    traj = str(row.get("deepseek_thinking_trajectory") or "").strip()
    att = str(row.get("deepseek_attempt") or "").strip()
    if not traj:
        return ""
    return f"{traj}\n</think>\n{att}" if att else traj


def select_length_order_traces(
    tokenizer,
    *,
    dataset_path: str = "simplescaling/s1K-1.1",
    split: str = "train",
    min_resp_tokens: int = 6500,
    max_resp_tokens: int = 11000,
    num_samples: int = 8,
    shuffle: bool = False,
) -> list[dict[str, Any]]:
    if shuffle:
        raise ValueError("RPKV calibration forbids shuffle; use length_order")
    from datasets import load_dataset

    ds = load_dataset(dataset_path, split=split)
    candidates: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        question = str(row.get("question") or "").strip()
        response = _build_response(row)
        if not question or not response:
            continue
        n_tok = len(tokenizer(response, add_special_tokens=False).input_ids)
        if not (min_resp_tokens <= n_tok <= max_resp_tokens):
            continue
        candidates.append(
            {
                "id": f"s1k_calib_{idx}",
                "dataset_index": idx,
                "prompt": question,
                "response": response,
                "n_resp_tokens": n_tok,
            }
        )
        if len(candidates) >= num_samples:
            break
    if len(candidates) < num_samples:
        raise RuntimeError(
            f"Only found {len(candidates)} usable traces, need {num_samples}. "
            "Refusing to silently lower N."
        )
    return candidates[:num_samples]
