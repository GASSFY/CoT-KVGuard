"""Small AIME rollout through the original paged fake-quantization path."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .bench_datasets import format_problem_prompt, load_benchmark_problems, score_completion
from .cot_kvguard import make_online_policy_fns
from .models import DEEPSEEK_R1_DISTILL_LLAMA_8B, get_adapter
from .offline_prior import load_prior_artifact
from .online_paged_quant import run_batched_paged_rollout
from .presets import sweet_271
from .probe_runner import compute_wo_channel_norms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id)
    parser.add_argument("--dataset", choices=("aime2025", "aime2026"), default="aime2025")
    parser.add_argument("--ids", nargs="+", help="Problem IDs, in the requested order")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--kernel-backend", choices=("torch", "triton", "triton_split", "triton_graph"), default="torch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/aime_smoke.json"))
    args = parser.parse_args()

    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)

    prior_file = Path(__file__).resolve().parents[1] / "artifacts" / "offline_head_prior.pt"
    prior, _ = load_prior_artifact(prior_file)
    if not isinstance(prior, torch.Tensor) or tuple(prior.shape) != (adapter.num_layers, adapter.num_kv_heads):
        raise ValueError("Offline head prior does not match the selected model")

    wo_norms = compute_wo_channel_norms(model)
    quant_page, post_page, flags = make_online_policy_fns(sweet_271(), wo_norms, prior)

    problems = load_benchmark_problems(args.dataset)
    if args.ids:
        selected = {str(problem_id) for problem_id in args.ids}
        problems = [p for p in problems if str(p["id"]) in selected]
        if len(problems) != len(selected):
            raise ValueError(f"Requested IDs not found: {selected - {str(p['id']) for p in problems}}")
    else:
        problems = problems[: args.limit]

    records = []
    for problem in problems:
        _, prompt = format_problem_prompt(problem, tokenizer)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
        from .kernels.runtime import kernel_backend
        with kernel_backend(args.kernel_backend):
            output = run_batched_paged_rollout(
                model, tokenizer, [prompt_ids], [len(prompt_ids)],
                max_total_new_tokens=[args.max_new_tokens],
                prefix_quant_fn=quant_page, suffix_quant_fn=quant_page,
                post_page_fn=post_page, sink=32, page_size=128,
                temperature=0.6, top_p=0.95, seed=args.seed,
                item_seeds=[args.seed], **flags,
            )[0]
        prediction, correct, valid_format = score_completion(problem, output["new_text"])
        record = {
            "kernel_backend": args.kernel_backend,
            "dataset": args.dataset, "id": str(problem["id"]), "seed": args.seed,
            "gold": problem["gold"], "prediction": prediction,
            "correct": correct, "valid_format": valid_format,
            "new_tokens": output["total_gen_tokens"],
            "completion": output["new_text"],
        }
        records.append(record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{args.dataset}/{problem['id']} correct={correct} tokens={record['new_tokens']}", flush=True)


if __name__ == "__main__":
    main()
