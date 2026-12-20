"""Stage B: Direct vs Propagated attention at sparse + dense checkpoints from stage A."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cot_kvguard.models import get_adapter
from cot_kvguard.probe_runner import compute_wo_channel_norms
from tests.rpkv.algorithms.sweet_ablations import make_paper_probe_policy
from tests.rpkv.evaluation.case_attn_effects import measure_propagated_and_direct, select_checkpoints
from tests.rpkv.evaluation.case_study_meta import CASE_EXPS, CASE_IDS, build_run_meta
from tests.rpkv.evaluation.io_utils import append_log, ensure_dir
from tests.rpkv.evaluation.load_aime_case_traces import DEFAULT_OUT, load_case_traces
from tests.rpkv.evaluation.run_aime_case_tf import load_frozen_maps


def _load_ref(out_dir: Path, tid: str) -> dict:
    path = out_dir / "ref_packs" / f"{tid}.pt"
    if not path.exists():
        raise FileNotFoundError(f"missing ref pack {path}; run stage A first")
    return torch.load(path, map_location="cpu", weights_only=False)


def _load_series_summary(out_dir: Path, tid: str, exp: str) -> dict:
    p = out_dir / exp / "samples" / f"{tid}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("series_summary", {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ids", type=int, nargs="+", default=list(CASE_IDS))
    parser.add_argument(
        "--exps",
        nargs="+",
        default=[e for e in CASE_EXPS if e != "BF16"],
        help="Propagated exps (Direct K/V always computed once per trace)",
    )
    parser.add_argument("--dense-radius", type=int, default=32)
    parser.add_argument("--dense-stride", type=int, default=8)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    append_log(out_dir, f"CMD stageB {' '.join(sys.argv)}")
    append_log(out_dir, f"START stageB {time.strftime('%Y-%m-%d %H:%M:%S')}")

    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else build_run_meta()
    meta["stage_b"] = {
        "direct_vs_propagated": True,
        "dense_radius": args.dense_radius,
        "dense_stride": args.dense_stride,
        "long_range_attn_recall_definition": meta.get("long_range_attn_recall_definition"),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    traces = load_case_traces(tokenizer, ids=tuple(args.ids))
    adapter = get_adapter(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)
    frozen = load_frozen_maps(out_dir, [t["trace_id"] for t in traces])

    for tr in traces:
        tid = tr["trace_id"]
        if tid not in frozen:
            raise RuntimeError(f"missing frozen maps for {tid}")
        ref = _load_ref(out_dir, tid)
        # Aggregate peak locs across quantized exps (prefer K-only then V-only then Full)
        first_flip = peak_kl = peak_dnll = -1
        for exp in ("K-only", "V-only", "Full"):
            ss = _load_series_summary(out_dir, tid, exp)
            if not ss:
                continue
            if first_flip < 0 and ss.get("first_top1_flip_abs_pos", -1) >= 0:
                first_flip = int(ss["first_top1_flip_abs_pos"])
            if peak_kl < 0:
                peak_kl = int(ss.get("peak_kl_abs_pos", -1))
            if peak_dnll < 0:
                peak_dnll = int(ss.get("peak_delta_nll_abs_pos", -1))

        checkpoints = select_checkpoints(
            prompt_len=tr["prompt_len"],
            seq_len=int(tr["input_ids"].shape[1]),
            sink=int(ref["sink"]),
            page_size=int(ref["page_size"]),
            first_flip_abs=first_flip,
            peak_kl_abs=peak_kl,
            peak_dnll_abs=peak_dnll,
            dense_radius=args.dense_radius,
            dense_stride=args.dense_stride,
        )
        append_log(out_dir, f"ATTN {tid} n_ckpt={len(checkpoints)} flip={first_flip} peak_kl={peak_kl}")

        # Direct effects once (independent of which exp; interventional K/V quant)
        direct_path = out_dir / "attn_direct" / f"{tid}.json"
        ensure_dir(out_dir / "attn_direct")
        if direct_path.exists():
            append_log(out_dir, f"SKIP direct {tid}")
            direct_payload = json.loads(direct_path.read_text())
        else:
            t0 = time.time()
            direct_only = measure_propagated_and_direct(
                model,
                tr,
                ref,
                wo_norms=wo,
                frozen_info=frozen[tid],
                checkpoints=checkpoints,
                page_quant_fn=None,
                post_page_hook=None,
            )
            direct_payload = {
                "trace_id": tid,
                "elapsed_sec": time.time() - t0,
                "direct_k": direct_only["direct_k"],
                "direct_v": direct_only["direct_v"],
                "checkpoints": checkpoints,
                "definition": direct_only["long_range_attn_recall_definition"],
                "status": "ok",
            }
            direct_path.write_text(json.dumps(direct_payload, indent=2, default=str), encoding="utf-8")
            append_log(out_dir, f"OK direct {tid} elapsed={direct_payload['elapsed_sec']:.1f}s")
            torch.cuda.empty_cache()

        for exp in args.exps:
            prop_path = out_dir / "attn_prop" / f"{tid}_{exp}.json"
            ensure_dir(out_dir / "attn_prop")
            if prop_path.exists():
                append_log(out_dir, f"SKIP prop {tid} {exp}")
                continue
            page_fn, post_fn, _ = make_paper_probe_policy(exp, wo, frozen_maps=frozen)
            t0 = time.time()
            pack = measure_propagated_and_direct(
                model,
                tr,
                ref,
                wo_norms=wo,
                frozen_info=frozen[tid],
                checkpoints=checkpoints,
                page_quant_fn=page_fn,
                post_page_hook=post_fn,
                compute_direct=False,
            )
            payload = {
                "trace_id": tid,
                "exp": exp,
                "elapsed_sec": time.time() - t0,
                "propagated": pack.get("propagated", []),
                # mirror direct pointers for convenience
                "direct_k_ref": str(direct_path),
                "checkpoints": checkpoints,
                "definition": pack["long_range_attn_recall_definition"],
                "status": "ok",
            }
            prop_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            append_log(out_dir, f"OK prop {tid} {exp} elapsed={payload['elapsed_sec']:.1f}s")
            torch.cuda.empty_cache()

    append_log(out_dir, f"DONE stageB {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(json.dumps({"out": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
