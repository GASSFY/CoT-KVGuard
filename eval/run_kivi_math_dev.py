"""KIVI-3 fake-quant rollout on MATH-Dev128. Accuracy-only; batch size is always 1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cot_kvguard.bench_datasets import (
    format_problem_prompt,
    load_math_dev128,
    score_completion,
    summarize_eval_records,
)
from cot_kvguard.cot_kvguard import make_kivi_online_fns
from cot_kvguard.models import DEEPSEEK_R1_DISTILL_LLAMA_8B, get_adapter
from cot_kvguard.online_paged_quant import run_batched_paged_rollout

METHOD = "kivi3"
K_BITS = 3
V_BITS = 3
GROUP_SIZE = 32
SINK = 32
PAGE_SIZE = 128


def _safe_name(item_id: str) -> str:
    return item_id.replace("/", "__")


def _record_path(output_dir: Path, item_id: str) -> Path:
    return output_dir / "items" / f"{_safe_name(item_id)}.json"


def _load_done(output_dir: Path) -> dict[str, dict]:
    done = {}
    item_dir = output_dir / "items"
    if not item_dir.exists():
        return done
    for path in sorted(item_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("method") == METHOD and "correct" in record and "new_tokens" in record:
            done[str(record["id"])] = record
    return done


def _group_accuracy(records: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record[key]), []).append(record)
    return {
        name: {
            "n": len(rows),
            "n_correct": int(sum(1 for row in rows if row["correct"])),
            "accuracy": round(float(sum(1 for row in rows if row["correct"]) / len(rows)), 5),
        }
        for name, rows in sorted(groups.items())
    }


def _write_summary(output_dir: Path, records: list[dict], max_new_tokens: int, subset: str) -> dict:
    summary = summarize_eval_records(records, max_budget=max_new_tokens)
    summary.pop("pass_at_1_16k", None)
    summary.pop("n_correct_16k", None)
    summary.update(
        {
            "method": METHOD,
            "k_bits": K_BITS,
            "v_bits": V_BITS,
            "group_size": GROUP_SIZE,
            "sink": SINK,
            "page_size": PAGE_SIZE,
            "batch_size": 1,
            "subset": subset,
            "model": DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id,
            "max_new_tokens": max_new_tokens,
            "temperature": 0.6,
            "top_p": 0.95,
            "valid_format_rate": round(
                float(sum(1 for record in records if record.get("valid_format")) / max(len(records), 1)),
                5,
            ),
            "by_level": _group_accuracy(records, "level"),
            "by_subject": _group_accuracy(records, "subject"),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"summary_{subset}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id)
    parser.add_argument("--subset", choices=("dev32", "dev64", "dev128"), default="dev128")
    parser.add_argument("--ids", nargs="+", help="Only run these manifest ids")
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--k-bits", type=int, default=K_BITS)
    parser.add_argument("--v-bits", type=int, default=V_BITS)
    parser.add_argument("--group-size", type=int, default=GROUP_SIZE)
    parser.add_argument("--output-dir", type=Path, default=Path("results/kivi3_math_dev"))
    args = parser.parse_args()
    if args.k_bits != args.v_bits:
        raise ValueError("This runner expects equal k_bits and v_bits for uniform KIVI-3")

    problems = load_math_dev128(args.subset)
    if args.ids:
        selected = set(args.ids)
        problems = [problem for problem in problems if problem["id"] in selected]
        missing = selected - {problem["id"] for problem in problems}
        if missing:
            raise ValueError(f"Requested IDs not found in {args.subset}: {sorted(missing)}")

    done = _load_done(args.output_dir)
    pending = []
    reused = []
    for problem in problems:
        previous = done.get(problem["id"])
        if (
            previous is not None
            and int(previous.get("max_new_tokens", -1)) == args.max_new_tokens
            and int(previous.get("k_bits", -1)) == args.k_bits
            and int(previous.get("group_size", -1)) == args.group_size
        ):
            reused.append(previous)
        else:
            pending.append(problem)
    print(
        f"method={METHOD} subset={args.subset} total={len(problems)} reuse={len(reused)} "
        f"pending={len(pending)} max_new_tokens={args.max_new_tokens} "
        f"k_bits={args.k_bits} group_size={args.group_size} batch_size=1",
        flush=True,
    )

    records = list(reused)
    if pending:
        adapter = get_adapter(args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda().eval()
        adapter.validate(model)
        quant_page, post_page, flags = make_kivi_online_fns(bits=args.k_bits, group_size=args.group_size)

        for problem in pending:
            _, prompt = format_problem_prompt(problem, tokenizer)
            prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
            with torch.inference_mode():
                output = run_batched_paged_rollout(
                    model,
                    tokenizer,
                    [prompt_ids],
                    [len(prompt_ids)],
                    max_total_new_tokens=[args.max_new_tokens],
                    prefix_quant_fn=quant_page,
                    suffix_quant_fn=quant_page,
                    post_page_fn=post_page,
                    sink=SINK,
                    page_size=PAGE_SIZE,
                    temperature=0.6,
                    top_p=0.95,
                    seed=0,
                    item_seeds=[int(problem["item_seed"])],
                    **flags,
                )[0]
            prediction, correct, valid_format = score_completion(problem, output["new_text"])
            new_tokens = int(output["total_gen_tokens"])
            record = {
                "method": METHOD,
                "model": args.model,
                "dataset": "math_dev128",
                "subset": args.subset,
                "id": problem["id"],
                "subject": problem["subject"],
                "level": problem["level"],
                "nest_rank": problem["nest_rank"],
                "item_seed": problem["item_seed"],
                "gold": problem["gold"],
                "prediction": prediction,
                "correct": correct,
                "valid_format": valid_format,
                "has_valid_format": valid_format,
                "new_tokens": new_tokens,
                "prompt_tokens": int(prompt_ids.shape[0]),
                "max_new_tokens": args.max_new_tokens,
                "hit_cap": new_tokens >= args.max_new_tokens - 4,
                "temperature": 0.6,
                "top_p": 0.95,
                "k_bits": args.k_bits,
                "v_bits": args.v_bits,
                "group_size": args.group_size,
                "sink": SINK,
                "page_size": PAGE_SIZE,
                "batch_size": 1,
                "completion": output["new_text"],
            }
            path = _record_path(args.output_dir, problem["id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            records.append(record)
            print(
                f"{problem['id']} correct={correct} format={valid_format} tokens={new_tokens}",
                flush=True,
            )

    by_id = {record["id"]: record for record in records}
    ordered_records = [by_id[problem["id"]] for problem in problems if problem["id"] in by_id]
    summary = _write_summary(args.output_dir, ordered_records, args.max_new_tokens, args.subset)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
