"""Build a reproducible offline long-range head prior artifact."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cot_kvguard.cot_kvguard import calibrate_disjoint_head_prior
from cot_kvguard.models import get_adapter
from cot_kvguard.offline_prior import load_calibration_traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/offline_head_prior.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_id = config["model"]
    adapter = get_adapter(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    adapter.validate(model)

    traces = load_calibration_traces({**config["dataset"], "seed": seed,
                                      "num_samples": config["num_samples"]})
    prior = calibrate_disjoint_head_prior(
        model, tokenizer, traces,
        sink=int(config.get("sink", 32)),
        max_cal_len=int(config.get("max_cal_len", 8192)),
    )
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": model_id,
        "seed": seed,
        "dataset": config["dataset"],
        "requested_num_samples": int(config["num_samples"]),
        "actual_num_samples": len(traces),
        "trace_ids": [row["id"] for row in traces],
        "sink": int(config.get("sink", 32)),
        "max_cal_len": int(config.get("max_cal_len", 8192)),
        "shape": list(prior.shape),
    }
    torch.save({"head_prior": prior.cpu(), "metadata": metadata}, output)
    print(json.dumps({"output": str(output), **metadata}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
