"""Long CoT with max_new_tokens>=1024 to observe behavior across T_cal=512.

Separate from GSM8K-256. Do not merge tables.
"""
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
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--dataset", default="aime2025")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out-root", type=Path, default=ROOT / "tests/rpkv/results")
    args = parser.parse_args()
    if args.max_new_tokens < 1024:
        raise SystemExit("long CoT requires max_new_tokens>=1024")

    out_dir = args.out_root / args.exp / f"long_cot_max{args.max_new_tokens}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")
    append_log(out_dir, "PURPOSE: observe quant behavior across T_cal=512")

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    quant, post, flags = make_experiment_policy(args.exp, wo)
    problems = load_benchmark_problems(args.dataset)[: args.n]

    completed = 0
    crossed = 0
    for i, problem in enumerate(problems):
        sid = f"{args.dataset}_{problem['id']}"
        if is_done(out_dir, sid):
            prev = json.loads((out_dir / "samples" / f"{sid}.json").read_text())
            crossed += int(prev.get("crossed_tcal_512", False))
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
            item_seeds=[args.seed + i], **flags,
        )[0]
        n_new = int(out["total_gen_tokens"])
        pred, correct, valid = score_completion(problem, out["new_text"])
        crossed_flag = n_new >= 512
        payload = {
            "id": sid, "exp": args.exp, "dataset": args.dataset,
            "gold": problem["gold"], "prediction": pred, "correct": correct,
            "valid_format": valid, "new_tokens": n_new,
            "crossed_tcal_512": crossed_flag,
            "quant_behavior_note": {
                "A0": "refresh fires near decode page for t_cal=512",
                "A1_family": "map frozen after prefill; already quantized before 512",
            },
            "completion": out["new_text"],
            "elapsed_sec": time.time() - t0,
        }
        write_sample(out_dir, sid, payload)
        crossed += int(crossed_flag)
        completed += 1
        append_log(out_dir, f"OK {sid} tokens={n_new} crossed512={crossed_flag} correct={correct}")
        torch.cuda.empty_cache()

    summary = {
        "exp": args.exp, "n_requested": args.n, "n_completed": completed,
        "n_crossed_tcal_512": crossed, "max_new_tokens": args.max_new_tokens,
        "command": cmd, "separate_from_gsm8k256": True,
    }
    write_summary(out_dir, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
