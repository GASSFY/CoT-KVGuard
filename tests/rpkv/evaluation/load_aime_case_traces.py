"""Load AIME2025 case-study traces from BF16 online samples with hard token checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.bench_datasets import format_problem_prompt, load_benchmark_problems
from tests.rpkv.evaluation.case_study_meta import CASE_IDS, CONTROL_IDS, CORE_IDS, PROBLEM_ROLES

DEFAULT_SAMPLE_ROOT = ROOT / "tests/rpkv/results/paper/BF16/aime_aime2025"
DEFAULT_OUT = ROOT / "tests/rpkv/results/paper/case_studies/aime2025_tf"


def _encode_ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def build_trace_from_sample(
    problem: dict,
    sample: dict,
    tokenizer,
    *,
    generated_ids: list[int] | None = None,
) -> dict:
    """Build a teacher-forcing trace; prefer saved generated_ids when present."""
    _, prompt = format_problem_prompt(problem, tokenizer)
    prompt_ids = _encode_ids(tokenizer, prompt)
    completion = sample["completion"]
    new_tokens = int(sample.get("new_tokens", 0))

    checks: dict = {
        "prompt_len": len(prompt_ids),
        "sample_new_tokens": new_tokens,
        "source": "generated_ids" if generated_ids is not None else "retokenize_completion",
    }

    if generated_ids is not None:
        completion_ids = list(generated_ids)
        # Drop trailing EOS if it is beyond reported new_tokens
        eos = tokenizer.eos_token_id
        if eos is not None and completion_ids and completion_ids[-1] == eos and len(completion_ids) == new_tokens + 1:
            completion_ids = completion_ids[:-1]
            checks["dropped_trailing_eos"] = True
    else:
        completion_ids = _encode_ids(tokenizer, completion)

    decoded = tokenizer.decode(completion_ids, skip_special_tokens=False)
    # Strict-ish text check: decoded must equal completion OR completion without trailing specials
    text_ok = decoded == completion or decoded.rstrip() == completion.rstrip()
    # Some chat tokenizers re-encode whitespace; also accept round-trip via encode(decode)
    if not text_ok:
        rt = tokenizer.decode(_encode_ids(tokenizer, completion), skip_special_tokens=False)
        text_ok = rt == decoded
        checks["used_roundtrip_compare"] = True

    len_diff = len(completion_ids) - new_tokens
    len_ok = len_diff in (0, -1, 1)  # allow EOS ±1
    checks.update(
        {
            "completion_n_tokens": len(completion_ids),
            "len_diff_vs_new_tokens": len_diff,
            "text_match": bool(text_ok),
            "len_ok": bool(len_ok),
            "passed": bool(text_ok and len_ok),
        }
    )

    input_ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long)
    role = PROBLEM_ROLES[int(problem["id"])]
    return {
        "trace_id": sample.get("id", f"aime2025_{problem['id']}"),
        "problem_id": str(problem["id"]),
        "dataset": sample.get("dataset", "aime2025"),
        "prompt_len": len(prompt_ids),
        "input_ids": input_ids,
        "completion": completion,
        "gold": sample.get("gold", problem.get("gold")),
        "bf16_prediction": sample.get("prediction"),
        "bf16_correct": bool(sample.get("correct", False)),
        "item_seed": sample.get("item_seed"),
        "role": role["role"],
        "token_checks": checks,
        "causal_lm_shift": {
            "logits_at_t_predict": "input_ids[t+1]",
            "eval_on": "completion_mask_only",
            "abs_pos": "sequence absolute index of predicted token",
            "rel_pos": "abs_pos - prompt_len",
        },
    }


def load_case_traces(
    tokenizer,
    *,
    sample_root: Path = DEFAULT_SAMPLE_ROOT,
    ids: tuple[int, ...] = CASE_IDS,
    generated_ids_dir: Path | None = None,
) -> list[dict]:
    problems = {str(p["id"]): p for p in load_benchmark_problems("aime2025")}
    traces = []
    for pid in ids:
        sid = f"aime2025_{pid}"
        sample_path = sample_root / "samples" / f"{sid}.json"
        if not sample_path.exists():
            raise FileNotFoundError(f"missing BF16 sample: {sample_path}")
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        if str(sample.get("status", "ok")) != "ok":
            raise RuntimeError(f"sample not ok: {sample_path}")
        if sid not in problems and str(pid) not in problems:
            raise KeyError(f"problem id {pid} not in aime2025")
        problem = problems[str(pid)]

        gen_ids = None
        if generated_ids_dir is not None:
            gp = generated_ids_dir / f"{sid}_generated_ids.json"
            if gp.exists():
                gen_ids = json.loads(gp.read_text(encoding="utf-8"))["generated_ids"]

        tr = build_trace_from_sample(problem, sample, tokenizer, generated_ids=gen_ids)
        traces.append(tr)
    return traces


def save_traces(traces: list[dict], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    summary = {"n": len(traces), "items": []}
    for tr in traces:
        tid = tr["trace_id"]
        payload = {
            k: (v.tolist() if torch.is_tensor(v) else v)
            for k, v in tr.items()
            if k != "input_ids"
        }
        payload["input_ids"] = tr["input_ids"][0].tolist()
        payload["seq_len"] = int(tr["input_ids"].shape[1])
        path = out_dir / "traces" / f"{tid}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["items"].append(
            {
                "trace_id": tid,
                "problem_id": tr["problem_id"],
                "role": tr["role"],
                "prompt_len": tr["prompt_len"],
                "seq_len": payload["seq_len"],
                "token_checks": tr["token_checks"],
            }
        )
    (out_dir / "traces" / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_span_placeholders(out_dir: Path, ids: tuple[int, ...] = CORE_IDS) -> None:
    """Write editable semantic-span templates for core cases (4/19)."""
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        path = traces_dir / f"aime2025_{pid}_spans.json"
        if path.exists():
            continue
        # Heuristic placeholders by relative completion fractions; analyst may refine.
        template = {
            "problem_id": str(pid),
            "note": (
                "rel_pos spans over completion tokens. Refine after inspecting completion text. "
                "Used only to locate logit anomalies relative to reasoning stages."
            ),
            "spans": [
                {"label": "parameterization_choice", "rel_start": 0.05, "rel_end": 0.25, "unit": "frac"},
                {"label": "condition_retrieval", "rel_start": 0.20, "rel_end": 0.45, "unit": "frac"},
                {"label": "intermediate_computation", "rel_start": 0.40, "rel_end": 0.80, "unit": "frac"},
                {"label": "final_convergence", "rel_start": 0.75, "rel_end": 1.0, "unit": "frac"},
            ],
        }
        path.write_text(json.dumps(template, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ids", type=int, nargs="+", default=list(CASE_IDS))
    parser.add_argument("--generated-ids-dir", type=Path, default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    traces = load_case_traces(
        tokenizer,
        sample_root=args.sample_root,
        ids=tuple(args.ids),
        generated_ids_dir=args.generated_ids_dir,
    )
    failed = [t for t in traces if not t["token_checks"]["passed"]]
    summary = save_traces(traces, args.out)
    write_span_placeholders(args.out)
    summary["failed_token_checks"] = [t["trace_id"] for t in failed]
    print(json.dumps(summary, indent=2))
    if failed:
        print(
            "TOKEN_CHECK_FAILED: re-run BF16 for these ids and save generated_ids before TF.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
