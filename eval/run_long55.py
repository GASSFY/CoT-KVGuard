"""Paired, resumable Long55 evaluation on one GPU."""
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cot_kvguard.bench_datasets import format_problem_prompt, load_math_dev128, score_completion
from cot_kvguard.cot_kvguard import make_kivi_online_fns
from cot_kvguard.models import DEEPSEEK_R1_DISTILL_LLAMA_8B, get_adapter
from cot_kvguard.online_paged_quant import run_batched_paged_rollout

ROOT = Path("results/long55")
MODEL = DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id
CAP = 16384


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def summarize(pairs):
    wins = sum(a["correct"] and not b["correct"] for a, b in pairs)
    losses = sum(b["correct"] and not a["correct"] for a, b in pairs)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    result = dict(paired=len(pairs), bf16_only=wins, kivi3_only=losses,
                  flips=n, gap_pp=100*(wins-losses)/len(pairs),
                  mcnemar_exact_p=min(1, 2*tail/2**n))
    for rows in zip(*pairs):
        result[rows[0]["method"]] = {key: sum(r[key] for r in rows)
                                     for key in ("correct", "hit_cap", "valid_format", "new_tokens")}
    save(ROOT / "summary.json", result)
    print(json.dumps(result), flush=True)


@torch.inference_mode()
def main():
    items = load_math_dev128("dev128", Path("data/math500_long55.jsonl"))
    assert len(items) == len({p["id"] for p in items}) == 55
    print("Loading", MODEL, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    get_adapter(MODEL).validate(model)
    quant, post, flags = make_kivi_online_fns(bits=3, group_size=32)
    pairs = []
    for item in items:
        item["dataset"] = "math500_long55"
        _, prompt = format_problem_prompt(item, tokenizer)
        ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
        pair = []
        for method in ("bf16", "kivi3"):
            kivi = method == "kivi3"
            path = ROOT / method / "items" / (item["id"].replace("/", "__") + ".json")
            meta = dict(item, method=method, model=MODEL, max_new_tokens=CAP,
                        temperature=0.6, top_p=0.95, batch_size=1, prompt_tokens=len(ids))
            if kivi:
                meta.update(k_bits=3, v_bits=3, group_size=32, sink=32, page_size=128)
            if path.exists():
                row = json.loads(path.read_text())
                if any(row.get(key) != value for key, value in meta.items()):
                    raise ValueError(f"Incompatible prior result: {path}")
            else:
                print(time.strftime("%T"), item["id"], method, flush=True)
                start = time.monotonic()
                fn = quant if kivi else None
                out = run_batched_paged_rollout(
                    model, tokenizer, [ids], [len(ids)], max_total_new_tokens=[CAP],
                    prefix_quant_fn=fn, suffix_quant_fn=fn, post_page_fn=post if kivi else None,
                    temperature=0.6, top_p=0.95, seed=0, item_seeds=[item["item_seed"]],
                    **(dict(flags, sink=32, page_size=128) if kivi else {}))[0]
                pred, ok, valid = score_completion(item, out["new_text"])
                count = int(out["total_gen_tokens"])
                row = dict(meta, prediction=pred, correct=ok, valid_format=valid,
                           has_valid_format=valid, new_tokens=count, hit_cap=count >= CAP-4,
                           completion=out["new_text"], seconds=time.monotonic()-start)
                save(path, row)
                print(method, count, ok, round(row["seconds"], 1), flush=True)
            pair.append(row)
        pairs.append(pair)
        summarize(pairs)


if __name__ == "__main__":
    main()
