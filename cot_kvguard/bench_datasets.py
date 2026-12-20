"""Standardized Benchmark Dataset Loader, Prompt Builder & Multi-Metric Scorer.

100% aligned with `Logitfill/evaluate.py` and `Logitfill/src/logitfill/benchmarks/aime.py`
across `aime2025`, `aime2026`, `gpqa_diamond`, `livecodebench`, `math500`, and `s1K-1.1`.
"""
from __future__ import annotations

import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
import numpy as np

MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MCQ_SUFFIX = (
    "\nPlease reason step by step. Put the final choice letter (A, B, C, or D) "
    "within \\boxed{}."
)

REFL_REGEX = re.compile(r"\b(wait|alternatively|recheck|let me check|hold on|double check|mistake|let's check)\b", re.I)


def last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed")
    if start < 0:
        start = text.rfind("\\fbox")
    if start < 0:
        return None
    opening = text.find("{", start)
    if opening < 0:
        return None
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : index]
    return None


def normalize_answer(text: str | None) -> str | None:
    if text is None:
        return None
    value = str(text).strip()
    value = value.replace(",", "")
    value = value.replace("\\!", "").replace("\\ ", "").replace(" ", "")
    value = value.replace("tfrac", "frac").replace("dfrac", "frac")
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\$", "").replace("$", "")
    value = value.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    value = value.rstrip(".")
    return value


def extract_answer(text: str) -> str | None:
    boxed = last_boxed(text)
    if boxed is not None:
        return normalize_answer(boxed)
    return normalize_answer(text.strip().splitlines()[-1] if text.strip() else None)


def answers_equal(prediction: str | None, gold: str | None) -> bool:
    left = normalize_answer(prediction)
    right = normalize_answer(gold)
    if left is None or right is None:
        return False
    return left == right


def extract_mcq_letter(text: str) -> str | None:
    boxed = last_boxed(text)
    if boxed:
        match = re.search(r"\b([A-D])\b", boxed.upper())
        if match:
            return match.group(1)
    last = text.strip().splitlines()[-1] if text.strip() else ""
    match = re.search(r"(?:answer|boxed)\s*[:\s]*\*?\*?([A-D])\b", last, flags=re.I)
    if match:
        return match.group(1).upper()
    match = re.search(r"\b([A-D])\b", last.upper())
    if match:
        return match.group(1)
    return extract_answer(text)


def extract_code(text: str) -> str:
    lines = text.split("\n")
    ticks = [i for i, line in enumerate(lines) if "```" in line]
    if len(ticks) < 2:
        return ""
    start, end = ticks[-2], ticks[-1]
    block = "\n".join(lines[start + 1 : end])
    if block.startswith("python"):
        block = block[len("python") :].lstrip("\n")
    return block


def _run_stdio(code: str, stdin_text: str, timeout: float = 6.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.py"
        path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                input=stdin_text,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout or "nonzero")[:200]
        return True, proc.stdout


def _run_fn(code: str, fn_name: str, args_text: str, timeout: float = 6.0) -> tuple[bool, str]:
    harness = (
        code
        + "\nimport json\n"
        + f"_args = json.loads({json.dumps(args_text)})\n"
        + f"_out = {fn_name}(*_args) if isinstance(_args, list) else {fn_name}(_args)\n"
        + "print(json.dumps(_out))\n"
    )
    return _run_stdio(harness, "", timeout=timeout)


def _normalize_io(text: str) -> str:
    return "\n".join(line.rstrip() for line in str(text).strip().splitlines()).strip()


def judge_code(completion: str, gold_payload: str) -> tuple[bool, str | None]:
    code = extract_code(completion)
    if not code.strip():
        return False, None
    sample = json.loads(gold_payload)
    fn_name = sample.get("fn_name")
    for inp, expected in zip(sample["inputs"], sample["outputs"]):
        if fn_name:
            ok, out = _run_fn(code, fn_name, inp if isinstance(inp, str) else json.dumps(inp))
            if not ok:
                return False, code
            try:
                got = json.loads(out)
                exp = json.loads(expected) if isinstance(expected, str) else expected
            except Exception:
                got, exp = _normalize_io(out), _normalize_io(expected)
            if got != exp:
                return False, code
        else:
            ok, out = _run_stdio(code, inp if isinstance(inp, str) else str(inp))
            if not ok or _normalize_io(out) != _normalize_io(expected):
                return False, code
    return True, code


def score_completion(problem: dict, text: str) -> tuple[str | None, bool, bool]:
    """Return `(prediction, correct, has_valid_final_format)`."""
    task = problem.get("task", "math")
    if task == "code":
        code = extract_code(text)
        has_fmt = bool(code.strip())
        ok, _ = judge_code(text, problem["gold"]) if has_fmt else (False, None)
        return ("pass" if ok else "fail"), ok, has_fmt
    if task == "mcq":
        has_fmt = last_boxed(text) is not None
        pred = extract_mcq_letter(text)
        return pred, answers_equal(pred, problem["gold"]), has_fmt
    has_fmt = last_boxed(text) is not None
    pred = extract_answer(text)
    return pred, answers_equal(pred, problem["gold"]), has_fmt


def count_reflections(text: str) -> int:
    return len(REFL_REGEX.findall(text))


def _decode_private(raw: str) -> list[dict]:
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def _adapt_lcb_row(row: dict, index: int) -> dict:
    public = json.loads(row["public_test_cases"])
    private = _decode_private(row["private_test_cases"])
    metadata = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
    starter = row.get("starter_code") or ""
    if starter:
        fmt = (
            "You will use the following starter code to write the solution to the problem "
            "and enclose your code within delimiters.\n"
            f"```python\n{starter}\n```\n"
        )
    else:
        fmt = (
            "Read the inputs from stdin solve the problem and write the answer to stdout "
            "(do not directly test on the sample inputs). Enclose your code within "
            "delimiters as follows.\n```python\n# YOUR CODE HERE\n```\n"
        )
    prompt = (
        f"### Question:\n{row['question_content']}\n\n"
        f"### Format: {fmt}\n### Answer: (use the provided format with backticks)\n\n"
    )
    gold = json.dumps(
        {
            "inputs": [t["input"] for t in public + private],
            "outputs": [t["output"] for t in public + private],
            "fn_name": metadata.get("func_name"),
        }
    )
    return {
        "id": str(row.get("question_id", index)),
        "prompt": prompt,
        "gold": gold,
        "task": "code",
        "dataset": "livecodebench",
    }


def load_benchmark_problems(dataset_name: str, limit: int | None = None) -> list[dict]:
    """Load `aime2024`, `aime2025`, `aime2026`, `gpqa_diamond`, `livecodebench`, or `math500` offline from HF cache."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    spec = {
        "aime2024": ("HuggingFaceH4/aime_2024", None, "train", "math", None),
        "aime2025": ("MathArena/aime_2025", "data/train-00000-of-00001.parquet", None, "math", None),
        "aime2026": ("MathArena/aime_2026", "data/train-00000-of-00001.parquet", None, "math", None),
        "math500": ("HuggingFaceH4/MATH-500", None, "test", "math", 100),
        "gpqa_diamond": ("fingertap/GPQA-Diamond", None, "test", "mcq", 100),
        "livecodebench": ("livecodebench/code_generation_lite", "test6.jsonl", None, "code", 100),
    }[dataset_name]

    repo, filename, split, suite, default_lim = spec
    eff_lim = limit if limit is not None else default_lim

    if filename:
        path = Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_files_only=True))
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            rows = [dict(r) for r in load_dataset("parquet", data_files=str(path), split="train")]
    else:
        rows = [dict(r) for r in load_dataset(repo, split=split)]

    problems = []
    for idx, row in enumerate(rows):
        if suite == "code":
            item = _adapt_lcb_row(row, idx)
        else:
            p_txt = row.get("prompt") or row.get("problem") or row.get("Problem") or row.get("question")
            g_txt = row.get("answer") or row.get("Answer") or row.get("gold")
            task = "mcq" if suite == "mcq" else "math"
            gold_s = str(g_txt).strip().upper() if task == "mcq" else str(g_txt)
            item = {
                "id": str(row.get("id", row.get("ID", row.get("problem_idx", idx)))),
                "prompt": str(p_txt),
                "gold": gold_s,
                "task": task,
                "dataset": dataset_name,
            }
        problems.append(item)
        if eff_lim is not None and len(problems) >= eff_lim:
            break
    return problems


MATH_DEV128_PATH = Path(__file__).resolve().parents[1] / "data" / "math_dev128.jsonl"
MATH_DEV128_META_PATH = MATH_DEV128_PATH.with_name("math_dev128_meta.json")
MATH_DEV_SUBSETS = {
    "dev32": 0,
    "dev64": 1,
    "dev128": 3,
}


def load_math_dev128(subset: str = "dev128", manifest: Path | None = None) -> list[dict]:
    """Load the frozen MATH-Dev128 manifest. `subset` is `dev32`, `dev64`, or `dev128`."""
    if subset not in MATH_DEV_SUBSETS:
        raise ValueError(f"Unknown MATH-Dev subset {subset}")
    path = Path(manifest) if manifest is not None else MATH_DEV128_PATH
    max_rank = MATH_DEV_SUBSETS[subset]
    problems = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row["nest_rank"]) > max_rank:
            continue
        problems.append(
            {
                "id": str(row["id"]),
                "prompt": str(row["problem"]),
                "gold": str(row["gold"]),
                "task": "math",
                "dataset": "math_dev128",
                "subject": row["subject"],
                "level": int(row["level"]),
                "nest_rank": int(row["nest_rank"]),
                "item_seed": int(row["item_seed"]),
                "source_index": int(row["source_index"]),
            }
        )
    return problems


def format_problem_prompt(problem: dict, tokenizer=None) -> tuple[str, str]:
    """Return `(user_content_with_suffix, chat_templated_prompt)`."""
    task = problem.get("task", "math")
    body = problem["prompt"]
    if task == "code":
        content = body
    elif task == "mcq":
        content = body + MCQ_SUFFIX
    else:
        content = body + MATH_SUFFIX
    if tokenizer is None:
        return content, content
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return content, templated


def summarize_eval_records(records: list[dict], max_budget: int = 32768) -> dict:
    """Compute comprehensive accuracy + length health + reflection behavior metrics."""
    if not records:
        return {}
    accs = [1.0 if r["correct"] else 0.0 for r in records]
    accs_16k = [1.0 if r.get("correct_at_16k", False) else 0.0 for r in records]
    lens = [int(r["new_tokens"]) for r in records]
    trunc_no_ans = [
        1.0 if (int(r["new_tokens"]) >= max_budget - 4 and not r.get("has_valid_format", False)) else 0.0
        for r in records
    ]
    hit_cap = [1.0 if int(r["new_tokens"]) >= max_budget - 4 else 0.0 for r in records]
    refls_per_1k = [
        float(r.get("n_reflections", count_reflections(r.get("completion", "")))) / max(int(r["new_tokens"]) / 1000.0, 0.1)
        for r in records
    ]
    return {
        "n_problems": len(records),
        "pass_at_1": round(float(np.mean(accs)), 5),
        "n_correct": int(sum(accs)),
        "pass_at_1_16k": round(float(np.mean(accs_16k)), 5),
        "n_correct_16k": int(sum(accs_16k)),
        "mean_new_tokens": round(float(np.mean(lens)), 1),
        "median_new_tokens": round(float(np.median(lens)), 1),
        "p90_new_tokens": round(float(np.percentile(lens, 90)), 1),
        "trunc_no_ans_rate": round(float(np.mean(trunc_no_ans)), 5),
        "hit_budget_rate": round(float(np.mean(hit_cap)), 5),
        "mean_refl_per_1k": round(float(np.mean(refls_per_1k)), 3),
    }
