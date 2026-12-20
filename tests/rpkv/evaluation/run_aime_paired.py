"""AIME 20 paired directional screen. Fixed ids/order/seeds. No significance claims."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.bench_datasets import format_problem_prompt, load_benchmark_problems, score_completion
from cot_kvguard.models import get_adapter
from cot_kvguard.online_paged_quant import run_batched_paged_rollout
from cot_kvguard.probe_runner import compute_wo_channel_norms
from tests.rpkv.algorithms.policies import make_experiment_policy
from tests.rpkv.evaluation.io_utils import append_log, is_done, write_sample, write_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="aime2025")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out-root", type=Path, default=ROOT / "tests/rpkv/results")
    parser.add_argument("--a0-dir", type=Path, default=None, help="A0 sample dir for flip table")
    args = parser.parse_args()

    out_dir = args.out_root / args.exp / "aime_paired"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")
    append_log(out_dir, "DIRECTIONAL SCREEN ONLY — no statistical significance")

    problems = load_benchmark_problems(args.dataset)[: args.n]
    # Persist fixed order
    (out_dir / "problem_order.json").write_text(
        json.dumps([{"id": str(p["id"]), "per_item_seed": args.seed + i} for i, p in enumerate(problems)], indent=2),
        encoding="utf-8",
    )

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    quant, post, flags = make_experiment_policy(args.exp, wo)

    a0_correct = {}
    if args.a0_dir and args.a0_dir.exists():
        for p in (args.a0_dir / "samples").glob("*.json"):
            obj = json.loads(p.read_text())
            a0_correct[obj["id"]] = bool(obj["correct"])

    completed = n_ok = 0
    flips = []
    for i, problem in enumerate(problems):
        sid = f"{args.dataset}_{problem['id']}"
        item_seed = args.seed + i
        if is_done(out_dir, sid):
            prev = json.loads((out_dir / "samples" / f"{sid}.json").read_text())
            n_ok += int(prev["correct"])
            completed += 1
            if sid in a0_correct and bool(prev["correct"]) != a0_correct[sid]:
                flips.append({"id": sid, "a0": a0_correct[sid], "exp": prev["correct"]})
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
        if sid in a0_correct:
            flip = {"a0_correct": a0_correct[sid], "exp_correct": bool(correct), "flipped": a0_correct[sid] != bool(correct)}
            if flip["flipped"]:
                flips.append({"id": sid, **flip})
        payload = {
            "id": sid, "exp": args.exp, "dataset": args.dataset,
            "item_seed": item_seed, "gold": problem["gold"],
            "prediction": pred, "correct": bool(correct), "valid_format": valid,
            "new_tokens": int(out["total_gen_tokens"]),
            "completion": out["new_text"],
            "flip_vs_a0": flip,
            "elapsed_sec": time.time() - t0,
            "scoring": "last_boxed + normalize_answer equality",
        }
        write_sample(out_dir, sid, payload)
        n_ok += int(correct)
        completed += 1
        append_log(out_dir, f"OK {sid} correct={correct} tokens={payload['new_tokens']} seed={item_seed}")
        torch.cuda.empty_cache()

    summary = {
        "exp": args.exp,
        "n_requested": args.n,
        "n_completed": completed,
        "n_correct": n_ok,
        "accuracy": n_ok / max(completed, 1),
        "flips_vs_a0": flips,
        "command": cmd,
        "disclaimer": "20-problem directional screen only; no statistical significance claimed",
    }
    write_summary(out_dir, summary)
    print(json.dumps(summary, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
