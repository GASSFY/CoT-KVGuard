"""Stage A: GT-prefix teacher-forced logit case study (AIME 3/4/17/19).

Counterfactual replay only — see case_study_meta.INTERPRETATION_BOUNDARY.
"""
from __future__ import annotations

import argparse
import hashlib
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
from cot_kvguard.probe_runner import (
    collect_bf16_reference_and_oracle_bank,
    compute_wo_channel_norms,
    evaluate_page_policy,
)
from tests.rpkv.algorithms.sweet_ablations import METRIC_SPEC, make_paper_probe_policy
from tests.rpkv.evaluation.case_study_meta import (
    CASE_EXPS,
    CASE_IDS,
    PROBLEM_ROLES,
    build_run_meta,
)
from tests.rpkv.evaluation.io_utils import append_log, ensure_dir
from tests.rpkv.evaluation.load_aime_case_traces import (
    DEFAULT_OUT,
    DEFAULT_SAMPLE_ROOT,
    load_case_traces,
    save_traces,
    write_span_placeholders,
)

REF_CACHE = "ref_packs"


def _maps_hash(info: dict) -> str:
    h = hashlib.sha256()
    h.update(str(info["p_cal"]).encode())
    h.update(np.asarray(info["cal_map"]).tobytes())
    h.update(np.asarray(info["prompt_map"]).tobytes())
    return h.hexdigest()[:16]


def save_frozen_maps(out_dir: Path, tid: str, info: dict) -> Path:
    d = ensure_dir(out_dir / "frozen_maps")
    path = d / f"{tid}.pt"
    payload = {
        "p_cal": int(info["p_cal"]),
        "prompt_map": np.asarray(info["prompt_map"]),
        "cal_map": np.asarray(info["cal_map"]),
        "periodic_maps": {int(k): np.asarray(v) for k, v in info.get("periodic_maps", {}).items()},
        "map_hash": _maps_hash(info),
        "q_stats_source": "teacher_forced_bf16_oracle",
        "disclaimer": (
            "Teacher-forced Q stats on BF16 GT prefix; not validated online deployment gains."
        ),
    }
    torch.save(payload, path)
    return path


def load_frozen_maps(out_dir: Path, tids: list[str]) -> dict[str, dict]:
    out = {}
    for tid in tids:
        path = out_dir / "frozen_maps" / f"{tid}.pt"
        if not path.exists():
            continue
        obj = torch.load(path, map_location="cpu", weights_only=False)
        out[tid] = {
            "p_cal": int(obj["p_cal"]),
            "prompt_map": obj["prompt_map"],
            "cal_map": obj["cal_map"],
            "periodic_maps": {int(k): v for k, v in obj.get("periodic_maps", {}).items()},
        }
    return out


def _save_npz(path: Path, series: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **series)


def _series_done(out_dir: Path, tid: str, exp: str) -> bool:
    return (out_dir / "per_token" / f"{tid}_{exp}.npz").exists() and (
        out_dir / exp / "samples" / f"{tid}.json"
    ).exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ids", type=int, nargs="+", default=list(CASE_IDS))
    parser.add_argument("--exps", nargs="+", default=list(CASE_EXPS))
    parser.add_argument("--skip-attn-in-a", action="store_true", default=True,
                        help="Skip end-of-seq attn probe during stage A (faster; stage B handles attn)")
    parser.add_argument("--measure-attn-in-a", action="store_false", dest="skip_attn_in_a")
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    append_log(out_dir, f"CMD {' '.join(sys.argv)}")
    append_log(out_dir, f"START stageA {time.strftime('%Y-%m-%d %H:%M:%S')}")

    meta = build_run_meta(
        stage="A_logit",
        model=args.model,
        command=" ".join(sys.argv),
        started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    traces = load_case_traces(tokenizer, sample_root=args.sample_root, ids=tuple(args.ids))
    failed = [t for t in traces if not t["token_checks"]["passed"]]
    save_traces(traces, out_dir)
    write_span_placeholders(out_dir)
    if failed:
        append_log(out_dir, f"TOKEN_CHECK_FAILED {[t['trace_id'] for t in failed]}")
        raise SystemExit(
            "Token alignment failed for some traces. "
            "Re-run BF16 online for those ids saving generated_ids, then retry."
        )

    adapter = get_adapter(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    wo = compute_wo_channel_norms(model)

    # Collect BF16 refs once per trace; freeze Full maps from the same ref_pack
    ref_dir = ensure_dir(out_dir / REF_CACHE)
    frozen: dict[str, dict] = load_frozen_maps(out_dir, [t["trace_id"] for t in traces])

    for tr in traces:
        tid = tr["trace_id"]
        pid = int(tr["problem_id"])
        role = PROBLEM_ROLES[pid]
        append_log(out_dir, f"REF {tid} role={role['role']} seq={tr['input_ids'].shape[1]}")
        ref_path = ref_dir / f"{tid}.pt"
        if ref_path.exists():
            ref = torch.load(ref_path, map_location="cpu", weights_only=False)
            # move large tensors lazily; evaluate will .to(device) as needed via model device
        else:
            t0 = time.time()
            ref = collect_bf16_reference_and_oracle_bank(model, tokenizer, tr)
            torch.save(ref, ref_path)
            append_log(out_dir, f"REF_OK {tid} elapsed={time.time()-t0:.1f}s")

        if tid not in frozen:
            from cot_kvguard.presets import sweet_271
            from tests.rpkv.algorithms.sweet_ablations import load_sweet_prior

            info = _extract_full_map_info(sweet_271(), wo, load_sweet_prior(), ref)
            save_frozen_maps(out_dir, tid, info)
            frozen[tid] = {
                "p_cal": info["p_cal"],
                "prompt_map": info["prompt_map"],
                "cal_map": info["cal_map"],
                "periodic_maps": info.get("periodic_maps", {}),
            }
            append_log(out_dir, f"FREEZE {tid} p_cal={info['p_cal']} hash={_maps_hash(info)}")

        # Ensure ref tensors stay on CPU; evaluate_page_policy moves what it needs
        for exp in args.exps:
            if _series_done(out_dir, tid, exp):
                append_log(out_dir, f"SKIP {tid} {exp}")
                continue
            append_log(out_dir, f"RUN {tid} {exp}")
            t0 = time.time()
            page_fn, post_fn, _ = make_paper_probe_policy(exp, wo, frozen_maps=frozen)
            metrics = evaluate_page_policy(
                model,
                tr,
                ref,
                page_fn,
                post_page_hook=post_fn,
                measure_attn_recall=not args.skip_attn_in_a,
                return_token_series=True,
            )
            series = metrics.pop("token_series")
            series_summary = metrics.pop("series_summary")
            _save_npz(out_dir / "per_token" / f"{tid}_{exp}.npz", series)
            sample = {
                "trace_id": tid,
                "problem_id": tr["problem_id"],
                "exp": exp,
                "role": role["role"],
                "interpretation": {
                    "study_type": meta["study_type"],
                    "measures": meta["measures"],
                    "tf_can_answer": role["tf_can_answer"],
                    "forbidden_claim": role["forbidden_claim"],
                },
                "elapsed_sec": time.time() - t0,
                "metrics": metrics,
                "series_summary": series_summary,
                "metric_spec": METRIC_SPEC,
                "map_frozen": True,
                "map_hash": _maps_hash(frozen[tid]),
                "seq_len": int(tr["input_ids"].shape[1]),
                "prompt_len": tr["prompt_len"],
                "status": "ok",
            }
            exp_dir = ensure_dir(out_dir / exp)
            (ensure_dir(exp_dir / "samples") / f"{tid}.json").write_text(
                json.dumps(sample, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
            )
            append_log(
                out_dir,
                f"OK {tid} {exp} first_flip={series_summary['first_top1_flip']} "
                f"p99_kl={series_summary['p99_kl']:.4g} "
                f"mean_dgt_nll={series_summary['mean_delta_gt_nll']:.4g} "
                f"elapsed={sample['elapsed_sec']:.1f}s",
            )
            torch.cuda.empty_cache()

    append_log(out_dir, f"DONE stageA {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(json.dumps({"out": str(out_dir), "frozen": list(frozen.keys())}, indent=2))


def _extract_full_map_info(cfg, wo, prior, ref_pack: dict) -> dict:
    """Build the same map info dict as make_probe_policy_fns._get_trace_maps (Full)."""
    from cot_kvguard.cot_kvguard import build_k_level_map

    ora = ref_pack["oracle"]
    n_pages = max(1, ref_pack["n_full_pages"])
    sink = ref_pack["sink"]
    p_sz = ref_pack["page_size"]
    raw_p_cal = max(0, (max(0, ref_pack["prompt_len"] - sink) + cfg.t_cal) // p_sz - 1)
    p_cal = min(n_pages - 1, raw_p_cal)
    if cfg.t_cal <= 300:
        q_cal = ora["early256_abs_q"]
        h_online = ora["online_tcal512_head_lr"]
    elif cfg.t_cal <= 700:
        q_cal = ora["early512_abs_q"]
        h_online = ora["online_tcal512_head_lr"]
    else:
        q_cal = ora["early1024_abs_q"]
        h_online = ora["online_tcal1024_head_lr"]
    use_fp16 = cfg.kc_mode == "prompt_fp16"
    init_kh = (
        "equal"
        if cfg.kh_mode == "online_tcal"
        else ("offline_prior" if cfg.kh_mode == "fusion" else cfg.kh_mode)
    )
    prompt_map = build_k_level_map(
        ora["prompt_abs_q"],
        ora["page_k_range"][:, 0],
        kh_mode=init_kh,
        target_k_bits=cfg.k_target_bits,
        use_fp16_top_tier=use_fp16,
        k_int8_frac=cfg.k_int8_frac,
        offline_head_prior=prior,
        online_head_mass=h_online,
    )
    cal_k_range = ora["page_k_range"][:, : p_cal + 1].mean(dim=1)
    cal_map = build_k_level_map(
        q_cal,
        cal_k_range,
        kh_mode=cfg.kh_mode,
        target_k_bits=cfg.k_target_bits,
        use_fp16_top_tier=use_fp16,
        k_int8_frac=cfg.k_int8_frac,
        offline_head_prior=prior,
        online_head_mass=h_online,
    )
    return {
        "p_cal": p_cal,
        "prompt_map": prompt_map,
        "cal_map": cal_map,
        "periodic_maps": {},
    }


if __name__ == "__main__":
    main()
