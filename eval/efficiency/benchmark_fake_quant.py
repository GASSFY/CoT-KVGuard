"""Profile memory and latency of the CoT-KVGuard fake-quant rollout.

This benchmark intentionally measures the reference SDPA path. It does not claim
kernel speedups. Run it from the repository root, for example:

python -m eval.efficiency.benchmark_fake_quant --context-lengths 2048 4096
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.models import DEEPSEEK_R1_DISTILL_LLAMA_8B, get_adapter
from cot_kvguard.online_paged_quant import run_batched_paged_rollout
from cot_kvguard.presets import sweet_271
from cot_kvguard.probe_runner import compute_wo_channel_norms
from .utils import benchmark_cuda, benchmark_wall


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_prompt(tokenizer, context_length: int) -> torch.Tensor:
    text = "a\n\n" * max(1, context_length)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    if ids.numel() < context_length:
        repeats = context_length // max(1, ids.numel()) + 1
        ids = ids.repeat(repeats)
    return ids[:context_length].contiguous()


def load_prior() -> torch.Tensor:
    path = Path(__file__).resolve().parents[2] / "artifacts" / "offline_head_prior.pt"
    prior = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(prior, torch.Tensor):
        raise TypeError(f"Expected tensor prior at {path}")
    return prior


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id)
    parser.add_argument("--context-lengths", nargs="+", type=int, default=[2048, 4096, 8192])
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("results/efficiency"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    seed_everything(args.seed)
    adapter = get_adapter(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)
    prior = load_prior()
    wo_norms = compute_wo_channel_norms(model)
    quant_fn, post_fn, flags = make_online_policy_fns(sweet_271(), wo_norms, prior)

    rows = []
    for context_length in args.context_lengths:
        prompt_ids = make_prompt(tokenizer, context_length)
        prompt_len = int(prompt_ids.numel())

        def run_plain() -> None:
            run_batched_paged_rollout(
                model, tokenizer, [prompt_ids], [prompt_len],
                max_total_new_tokens=[args.decode_tokens], seed=args.seed,
                item_seeds=[args.seed], sink=32, page_size=128,
                temperature=0.6, top_p=0.95,
            )

        def run_quant() -> None:
            run_batched_paged_rollout(
                model, tokenizer, [prompt_ids], [prompt_len],
                max_total_new_tokens=[args.decode_tokens], seed=args.seed,
                item_seeds=[args.seed], sink=32, page_size=128,
                temperature=0.6, top_p=0.95,
                prefix_quant_fn=quant_fn, suffix_quant_fn=quant_fn,
                post_page_fn=post_fn, **flags,
            )

        plain_ms, plain_mem = benchmark_cuda(run_plain, warmup_steps=args.warmup, measure_steps=args.steps)
        quant_ms, quant_mem = benchmark_cuda(run_quant, warmup_steps=args.warmup, measure_steps=args.steps)
        plain_e2e = benchmark_wall(run_plain)
        quant_e2e = benchmark_wall(run_quant)
        row = {
            "context_length": context_length,
            "decode_tokens": args.decode_tokens,
            "plain": {"latency_ms": plain_ms, "peak_allocated_mib": plain_mem, "e2e_ms": plain_e2e},
            "cot_kvguard_271b": {"latency_ms": quant_ms, "peak_allocated_mib": quant_mem, "e2e_ms": quant_e2e},
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "fake_quant_benchmark.json"
    output.write_text(json.dumps({"model": args.model, "seed": args.seed, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
