"""Paper teacher-forcing for sweet_271 ablations. Writes under tests/rpkv/results/paper/<exp>/."""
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

from cot_kvguard.models import get_adapter
from cot_kvguard.probe_runner import (
    aggregate_policy_results,
    collect_bf16_reference_and_oracle_bank,
    compute_wo_channel_norms,
    evaluate_page_policy,
)
from tests.rpkv.algorithms.sweet_ablations import METRIC_SPEC, PAPER_EXPS, make_paper_probe_policy
from tests.rpkv.evaluation.io_utils import append_log, is_done, write_sample, write_summary
from tests.rpkv.evaluation.run_teacher_forcing import load_heldout_traces


def reuse_full_from_a0(out_dir: Path) -> bool:
    src = ROOT / "tests/rpkv/results/A0/teacher_forcing"
    if not (src / "summary.json").exists():
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy samples + summary; annotate reuse
    if (src / "samples").exists():
        dst_samples = out_dir / "samples"
        if dst_samples.exists():
            shutil.rmtree(dst_samples)
        shutil.copytree(src / "samples", dst_samples)
    summary = json.loads((src / "summary.json").read_text())
    summary["exp"] = "Full"
    summary["reused_from"] = str(src)
    summary["metric_spec"] = METRIC_SPEC
    summary["note"] = "Reused A0 TF as Full/KV; attn_out_mse may be absent in older samples"
    write_summary(out_dir, summary)
    append_log(out_dir, f"REUSED A0 TF from {src}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, choices=list(PAPER_EXPS))
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--max-cal-len", type=int, default=4096)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out-root", type=Path, default=ROOT / "tests/rpkv/results/paper")
    parser.add_argument("--reuse-a0-for-full", action="store_true", default=True)
    parser.add_argument("--no-reuse-a0-for-full", action="store_false", dest="reuse_a0_for_full")
    args = parser.parse_args()

    exp = "Full" if args.exp == "KV" else args.exp
    out_dir = args.out_root / exp / "teacher_forcing"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(sys.argv)
    append_log(out_dir, f"CMD {cmd}")
    append_log(out_dir, f"START {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if exp == "Full" and args.reuse_a0_for_full and args.max_cal_len == 4096 and args.n == 24:
        if reuse_full_from_a0(out_dir):
            # Also symlink KV
            kv_dir = args.out_root / "KV" / "teacher_forcing"
            kv_dir.parent.mkdir(parents=True, exist_ok=True)
            if not kv_dir.exists():
                try:
                    kv_dir.symlink_to(out_dir.resolve())
                except Exception:
                    shutil.copytree(out_dir, kv_dir, dirs_exist_ok=True)
            print(json.dumps({"exp": exp, "reused": True}, indent=2))
            return

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    page_fn, post_fn, _ = make_paper_probe_policy(exp, wo)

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
        payload = {
            "trace_id": tid,
            "exp": exp,
            "elapsed_sec": time.time() - t0,
            "metrics": metrics,
            "metric_spec": METRIC_SPEC,
            "seq_len": int(tr["input_ids"].shape[1]),
            "prompt_len": tr["prompt_len"],
            "max_cal_len": args.max_cal_len,
        }
        write_sample(out_dir, tid, payload)
        per_trace.append(metrics)
        completed += 1
        append_log(
            out_dir,
            f"OK {tid} delta_nll={metrics['overall']['delta_nll']:.6f} "
            f"attn_out_mse={metrics.get('attn_out_mse', 0):.6g}",
        )
        torch.cuda.empty_cache()

    summary = {
        "exp": exp,
        "n_requested": args.n,
        "n_completed": completed,
        "command": cmd,
        "metric_spec": METRIC_SPEC,
        "max_cal_len": args.max_cal_len,
        "aggregate": aggregate_policy_results(per_trace) if per_trace else {},
        "primary_metric": "delta_nll",
    }
    write_summary(out_dir, summary)
    append_log(out_dir, f"DONE completed={completed}")
    print(json.dumps(summary, indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
