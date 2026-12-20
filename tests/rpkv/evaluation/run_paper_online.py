"""Paper online rollouts: AIME / GSM8K using sweet_ablations online policies."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.bench_datasets import (
    answers_equal,
    extract_answer,
    format_problem_prompt,
    load_benchmark_problems,
    score_completion,
)
from cot_kvguard.models import get_adapter
from cot_kvguard.online_paged_quant import run_batched_paged_rollout
from cot_kvguard.probe_runner import compute_wo_channel_norms
from tests.rpkv.algorithms.sweet_ablations import PAPER_EXPS, make_paper_online_policy
from tests.rpkv.evaluation.io_utils import append_log, is_done, length_bucket_gsm8k, write_sample, write_summary


def _load_model(model_id: str):
    adapter = get_adapter(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    return model, tokenizer, wo


def run_aime(args):
    exp = "Full" if args.exp == "KV" else args.exp
    tag = f"aime_{args.dataset}"
    out_dir = args.out_root / exp / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")
    append_log(out_dir, "DIRECTIONAL SCREEN ONLY — no statistical significance")

    # Reuse A0 aime_paired as Full aime2025 when possible
    if (
        exp == "Full"
        and args.dataset == "aime2025"
        and args.reuse_a0
        and (ROOT / "tests/rpkv/results/A0/aime_paired/summary.json").exists()
    ):
        src = ROOT / "tests/rpkv/results/A0/aime_paired"
        if (src / "samples").exists() and not (out_dir / "samples").exists():
            shutil.copytree(src / "samples", out_dir / "samples")
        summary = json.loads((src / "summary.json").read_text())
        summary["exp"] = "Full"
        summary["dataset"] = "aime2025"
        summary["reused_from"] = str(src)
        write_summary(out_dir, summary)
        append_log(out_dir, f"REUSED {src}")
        print(json.dumps(summary, indent=2)[:2000])
        return

    problems = load_benchmark_problems(args.dataset)[: args.n]
    (out_dir / "problem_order.json").write_text(
        json.dumps(
            [{"id": str(p["id"]), "per_item_seed": args.seed + i} for i, p in enumerate(problems)],
            indent=2,
        ),
        encoding="utf-8",
    )
    model, tokenizer, wo = _load_model(args.model)
    quant, post, flags = make_paper_online_policy(exp, wo)

    ref_correct = {}
    if args.ref_dir and Path(args.ref_dir).exists():
        for p in (Path(args.ref_dir) / "samples").glob("*.json"):
            obj = json.loads(p.read_text())
            ref_correct[obj["id"]] = bool(obj["correct"])

    completed = n_ok = 0
    flips = []
    for i, problem in enumerate(problems):
        sid = f"{args.dataset}_{problem['id']}"
        item_seed = args.seed + i
        if is_done(out_dir, sid):
            prev = json.loads((out_dir / "samples" / f"{sid}.json").read_text())
            n_ok += int(prev["correct"])
            completed += 1
            continue
        _, prompt = format_problem_prompt(problem, tokenizer)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
        t0 = time.time()
        out = run_batched_paged_rollout(
            model, tokenizer, [prompt_ids], [len(prompt_ids)],
            max_total_new_tokens=[args.max_new_tokens],
            prefix_quant_fn=quant, suffix_quant_fn=quant, post_page_fn=post,
            sink=32, page_size=128, temperature=0.6, top_p=0.95, seed=args.seed,
            item_seeds=[item_seed], **flags,
        )[0]
        pred, correct, valid = score_completion(problem, out["new_text"])
        flip = None
        if sid in ref_correct:
            flip = {
                "ref_correct": ref_correct[sid],
                "exp_correct": bool(correct),
                "flipped": ref_correct[sid] != bool(correct),
            }
            if flip["flipped"]:
                flips.append({"id": sid, **flip})
        payload = {
            "id": sid, "exp": exp, "dataset": args.dataset,
            "item_seed": item_seed, "gold": problem["gold"],
            "prediction": pred, "correct": bool(correct), "valid_format": valid,
            "new_tokens": int(out["total_gen_tokens"]),
            "completion": out["new_text"],
            "flip_vs_ref": flip,
            "elapsed_sec": time.time() - t0,
        }
        write_sample(out_dir, sid, payload)
        n_ok += int(correct)
        completed += 1
        append_log(out_dir, f"OK {sid} correct={correct} tok={payload['new_tokens']}")
        torch.cuda.empty_cache()

    summary = {
        "exp": exp,
        "dataset": args.dataset,
        "n_requested": args.n,
        "n_completed": completed,
        "n_correct": n_ok,
        "accuracy": n_ok / max(completed, 1),
        "flips_vs_ref": flips,
        "command": cmd,
        "disclaimer": "directional screen only; no statistical significance claimed",
    }
    write_summary(out_dir, summary)
    print(json.dumps(summary, indent=2)[:2500])


def run_gsm8k(args):
    exp = "Full" if args.exp == "KV" else args.exp
    out_dir = args.out_root / exp / f"gsm8k_max{args.max_new_tokens}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = []
    for i in range(min(args.n, len(ds))):
        row = ds[i]
        problems.append({
            "id": f"gsm8k_{i}",
            "question": row["question"],
            "gold": row["answer"].split("####")[-1].strip(),
            "index": i,
        })

    model, tokenizer, wo = _load_model(args.model)
    quant, post, flags = make_paper_online_policy(exp, wo)

    buckets = {"less_half": 0, "half_to_cap": 0, "hit_cap": 0}
    n_correct = completed = 0
    for i, prob in enumerate(problems):
        sid = prob["id"]
        if is_done(out_dir, sid):
            prev = json.loads((out_dir / "samples" / f"{sid}.json").read_text())
            buckets[prev["length_bucket"]] = buckets.get(prev["length_bucket"], 0) + 1
            n_correct += int(prev["correct"])
            completed += 1
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prob["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}],
            tokenize=False, add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
        t0 = time.time()
        out = run_batched_paged_rollout(
            model, tokenizer, [prompt_ids], [len(prompt_ids)],
            max_total_new_tokens=[args.max_new_tokens],
            prefix_quant_fn=quant, suffix_quant_fn=quant, post_page_fn=post,
            sink=32, page_size=128, temperature=0.6, top_p=0.95, seed=args.seed,
            item_seeds=[args.seed + i], **flags,
        )[0]
        text = out["new_text"]
        n_new = int(out["total_gen_tokens"])
        pred = extract_answer(text)
        correct = answers_equal(pred, prob["gold"])
        bucket = length_bucket_gsm8k(n_new, args.max_new_tokens)
        buckets[bucket] = buckets.get(bucket, 0) + 1
        payload = {
            "id": sid, "exp": exp, "gold": prob["gold"], "prediction": pred,
            "correct": bool(correct), "has_boxed": "\\boxed" in text,
            "new_tokens": n_new, "length_bucket": bucket,
            "completion": text, "elapsed_sec": time.time() - t0,
            "max_new_tokens": args.max_new_tokens,
        }
        write_sample(out_dir, sid, payload)
        n_correct += int(correct)
        completed += 1
        append_log(out_dir, f"OK {sid} correct={correct} bucket={bucket} tok={n_new}")
        torch.cuda.empty_cache()

    summary = {
        "exp": exp,
        "n_requested": args.n,
        "n_completed": completed,
        "accuracy": n_correct / max(completed, 1),
        "n_correct": n_correct,
        "buckets": buckets,
        "max_new_tokens": args.max_new_tokens,
        "command": cmd,
        "disclaimer": "GSM8K with raised max_new; buckets relative to cap",
    }
    write_summary(out_dir, summary)
    print(json.dumps(summary, indent=2)[:2500])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("aime", "gsm8k"), required=True)
    parser.add_argument("--exp", required=True, choices=list(PAPER_EXPS))
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--dataset", default="aime2025")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out-root", type=Path, default=ROOT / "tests/rpkv/results/paper")
    parser.add_argument("--ref-dir", type=Path, default=None)
    parser.add_argument("--reuse-a0", action="store_true", default=True)
    parser.add_argument("--no-reuse-a0", action="store_false", dest="reuse_a0")
    args = parser.parse_args()
    if args.task == "aime":
        run_aime(args)
    else:
        run_gsm8k(args)


if __name__ == "__main__":
    main()
