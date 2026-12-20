"""GSM8K short generation. max_new=256; buckets less_128 / 128_to_256 / hit_cap.

Do NOT treat these results as long-context or crossing T_cal=512.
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

from cot_kvguard.bench_datasets import answers_equal, extract_answer, last_boxed
from cot_kvguard.models import get_adapter
from cot_kvguard.online_paged_quant import run_batched_paged_rollout
from cot_kvguard.probe_runner import compute_wo_channel_norms
from tests.rpkv.algorithms.policies import make_experiment_policy
from tests.rpkv.evaluation.io_utils import append_log, is_done, length_bucket_gsm8k, write_sample, write_summary


def load_gsm8k(n: int = 32, seed: int = 0):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    # Fixed first n for reproducibility (not shuffle) — document as fixed slice
    rows = []
    for i in range(min(n, len(ds))):
        row = ds[i]
        rows.append({
            "id": f"gsm8k_{i}",
            "question": row["question"],
            "gold": row["answer"].split("####")[-1].strip(),
            "index": i,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out-root", type=Path, default=ROOT / "tests/rpkv/results")
    args = parser.parse_args()
    if args.max_new_tokens != 256:
        # Still allow override but label carefully
        pass

    out_dir = args.out_root / args.exp / f"gsm8k_max{args.max_new_tokens}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")
    append_log(out_dir, "NOTE: short-gen only; not long-context / not T_cal=512 crossing")

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    quant, post, flags = make_experiment_policy(args.exp, wo)

    problems = load_gsm8k(args.n, args.seed)
    buckets = {"less_128": 0, "128_to_256": 0, "hit_cap": 0}
    n_correct = 0
    completed = 0
    for i, prob in enumerate(problems):
        sid = prob["id"]
        if is_done(out_dir, sid):
            prev = json.loads((out_dir / "samples" / f"{sid}.json").read_text())
            buckets[prev["length_bucket"]] += 1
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
        # Quant coverage proxies
        coverage = {
            "prompt_len": int(len(prompt_ids)),
            "new_tokens": n_new,
            "note_a0": "A0 keeps early K BF16 until t_cal=512 pages sealed",
            "note_a1": "A1/A2/A3 freeze map after prefill and quantize sealed pages",
            "prefill_quant_elapsed_proxy_sec": None,
        }
        payload = {
            "id": sid, "exp": args.exp, "gold": prob["gold"], "prediction": pred,
            "correct": bool(correct), "has_boxed": last_boxed(text) is not None,
            "new_tokens": n_new, "length_bucket": bucket,
            "completion": text, "elapsed_sec": time.time() - t0,
            "quant_coverage": coverage, "max_new_tokens": args.max_new_tokens,
        }
        write_sample(out_dir, sid, payload)
        buckets[bucket] += 1
        n_correct += int(correct)
        completed += 1
        append_log(out_dir, f"OK {sid} correct={correct} tokens={n_new} bucket={bucket}")
        torch.cuda.empty_cache()

    summary = {
        "exp": args.exp,
        "n_requested": args.n,
        "n_completed": completed,
        "accuracy": n_correct / max(completed, 1),
        "buckets": buckets,
        "max_new_tokens": args.max_new_tokens,
        "command": cmd,
        "disclaimer": "GSM8K short generation only; not long-context; not T_cal crossing",
    }
    write_summary(out_dir, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
