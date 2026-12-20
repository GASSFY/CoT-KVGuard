"""Held-out teacher-forcing continuous metrics. Resume-safe.

A0 Early Decode Q uses Ground-Truth prefix (early512_abs_q from oracle bank).
Primary metric: ΔNLL. Logit KL direction: KL(P_ref || P_exp).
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

from cot_kvguard.models import get_adapter
from cot_kvguard.probe_runner import (
    aggregate_policy_results,
    collect_bf16_reference_and_oracle_bank,
    compute_wo_channel_norms,
    evaluate_page_policy,
)
from tests.rpkv.algorithms.probe_policies import METRIC_SPEC, make_probe_experiment_policy
from tests.rpkv.evaluation.io_utils import append_log, is_done, write_sample, write_summary

CALIB_IDS = {
    "s1k_calib_0", "s1k_calib_3", "s1k_calib_4", "s1k_calib_6",
    "s1k_calib_7", "s1k_calib_8", "s1k_calib_9", "s1k_calib_12",
}


def load_heldout_traces(tokenizer, n: int = 24, max_cal_len: int = 4096):
    src = json.loads((ROOT / "results/prior_sample_count_head_compare.json").read_text())
    held = [t for t in src["trace_meta"] if t["id"] not in CALIB_IDS][:n]
    from datasets import load_dataset
    ds = load_dataset("simplescaling/s1K-1.1", split="train")
    traces = []
    for meta in held:
        row = ds[int(meta["dataset_index"])]
        question = str(row.get("question") or "").strip()
        traj = str(row.get("deepseek_thinking_trajectory") or "").strip()
        att = str(row.get("deepseek_attempt") or "").strip()
        response = f"{traj}\n</think>\n{att}" if att else traj
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        p_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
        r_ids = tokenizer(response, add_special_tokens=False, return_tensors="pt").input_ids
        ids = torch.cat([p_ids, r_ids], dim=1)[:, :max_cal_len]
        traces.append({
            "trace_id": meta["id"],
            "dataset_index": meta["dataset_index"],
            "prompt_len": int(p_ids.shape[1]),
            "input_ids": ids,
            "n_resp_tokens": meta["n_resp_tokens"],
        })
    return traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--max-cal-len", type=int, default=4096)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out-root", type=Path, default=ROOT / "tests/rpkv/results")
    args = parser.parse_args()

    out_dir = args.out_root / args.exp / "teacher_forcing"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")
    append_log(out_dir, f"START {time.strftime('%Y-%m-%d %H:%M:%S')}")

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    page_fn, post_fn, _ = make_probe_experiment_policy(args.exp, wo)

    traces = load_heldout_traces(tokenizer, args.n, args.max_cal_len)
    append_log(out_dir, f"traces={len(traces)} ids={[t['trace_id'] for t in traces]}")

    per_trace = []
    completed = 0
    for i, tr in enumerate(traces):
        tid = tr["trace_id"]
        if is_done(out_dir, tid):
            payload = json.loads((out_dir / "samples" / f"{tid}.json").read_text())
            per_trace.append(payload["metrics"])
            completed += 1
            append_log(out_dir, f"SKIP done {tid}")
            continue
        append_log(out_dir, f"RUN {i+1}/{len(traces)} {tid}")
        t0 = time.time()
        ref = collect_bf16_reference_and_oracle_bank(model, tokenizer, tr)
        metrics = evaluate_page_policy(model, tr, ref, page_fn, post_page_hook=post_fn)
        # Attach R_prompt / R_decode diagnostics from oracle
        ora = ref["oracle"]
        sink, psz = ref["sink"], ref["page_size"]
        prompt_pages = max(1, min(ref["n_full_pages"], (max(0, tr["prompt_len"] - sink) + psz - 1) // psz))
        r_prompt = ora["page_k_range"][:, :prompt_pages].mean(dim=1)
        # decode window ~512 tokens after prompt
        p_cal = max(0, (max(0, tr["prompt_len"] - sink) + 512) // psz - 1)
        p_cal = min(ref["n_full_pages"] - 1, p_cal)
        r_dec = ora["page_k_range"][:, : p_cal + 1].mean(dim=1)
        payload = {
            "trace_id": tid,
            "exp": args.exp,
            "elapsed_sec": time.time() - t0,
            "metrics": metrics,
            "metric_spec": METRIC_SPEC,
            "k_range_shift": {
                "mae": float((r_prompt - r_dec).abs().mean()),
                "corr": float(torch.corrcoef(torch.stack([r_prompt.reshape(-1), r_dec.reshape(-1)]))[0, 1]),
            },
            "seq_len": int(tr["input_ids"].shape[1]),
            "prompt_len": tr["prompt_len"],
        }
        write_sample(out_dir, tid, payload)
        per_trace.append(metrics)
        completed += 1
        append_log(out_dir, f"OK {tid} delta_nll={metrics['overall']['delta_nll']:.6f}")
        torch.cuda.empty_cache()

    summary = {
        "exp": args.exp,
        "n_requested": args.n,
        "n_completed": completed,
        "command": cmd,
        "metric_spec": METRIC_SPEC,
        "aggregate": aggregate_policy_results(per_trace) if per_trace else {},
        "primary_metric": "delta_nll",
    }
    write_summary(out_dir, summary)
    append_log(out_dir, f"DONE completed={completed}")
    print(json.dumps(summary, indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
