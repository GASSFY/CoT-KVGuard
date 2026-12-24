"""Single-GPU AIME60 paired experiment. Run via python -m eval.aime_watch."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path("results/aime60_round1")
METHODS = {"mix248": (2.953125, 2), "e11_248": (2.453125, 2.5), "bf16": (16, 16)}
ROUND1 = ROOT
ABLATIONS = os.environ.get("AIME_STAGE2") == "1"
CONTROL = os.environ.get("AIME_CONTROL")
ROUND4 = os.environ.get("AIME_ROUND4") == "1"
FREEZE = os.environ.get("AIME_FREEZE") == "1"
PARTIAL = os.environ.get("AIME_PARTIAL") == "1"
QWEN_SEALED = os.environ.get("AIME_QWEN_SEALED") == "1"
CROSS = QWEN_SEALED or PARTIAL or os.environ.get("AIME_CROSS") == "1"
if CROSS:
    if FREEZE or ROUND4 or CONTROL or ABLATIONS:
        raise ValueError("Conflicting rounds")
    ROOT = Path("results/freeze/cross")
    METHODS = dict.fromkeys(("sealed_seed0","qwen_e01_seed0","qwen_mix_seed0",
                             "qwen_abs_seed0","sealed_seed1","uniform_seed1"),(2.453125,2.5))
    METHODS["qwen_mix_seed0"]=(2.953125,2)
    if QWEN_SEALED:
        if PARTIAL:
            raise ValueError("Conflicting normalization policies")
        ROOT = Path("results/freeze/qwen_sealed")
        METHODS = {"qwen_sealed_seed0": (2.453125,2.5)}
    if PARTIAL:
        ROOT = Path("results/freeze/partial")
        METHODS = dict.fromkeys(("qwen_half_seed0","half_seed0","half_seed1"),(2.453125,2.5))
if FREEZE:
    if ROUND4 or CONTROL or ABLATIONS:
        raise ValueError("Conflicting rounds")
    ROOT = Path("results/freeze/absolute")
    METHODS = dict.fromkeys(("abs_seed0","abs_seed1"),(2.453125,2.5))
if ROUND4:
    if CONTROL or ABLATIONS:
        raise ValueError("Conflicting rounds")
    ROOT = Path("results/aime60_round4")
    METHODS = {"perm_e01": (2.453125,2.5), "flat_k": (2.953125,2),
               "e01_seed1": (2.453125,2.5), "mix_seed1": (2.953125,2)}
if CONTROL:
    if ABLATIONS or CONTROL not in ("ours_k", "dist_e01"):
        raise ValueError("Invalid experiment selection")
    ROOT = Path("results/aime60_round3") / CONTROL
    METHODS = {CONTROL: (2.953125, 2) if CONTROL == "ours_k" else (2.453125, 2.5)}
if ABLATIONS:
    ROOT = Path("results/aime60_round2")
    METHODS = dict.fromkeys(("e00_248", "e10_248", "e01_248"), (2.453125, 2.5))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def summarize():
    data = {}
    for method in [*METHODS, *(["e11_248"] if ABLATIONS else [])]:
        base = ROUND1 if method == "e11_248" else ROOT
        records = [json.loads(p.read_text()) for p in (base / method).glob("*.json")]
        data[method] = {(r["dataset"], r["id"]): r for r in records}
    if CONTROL:
        for m, source in (("mix248", ROUND1), ("e01_248", Path("results/aime60_round2"))):
            records = [json.loads(p.read_text()) for p in (source / m).glob("*.json")]
            data[m] = {(r["dataset"], r["id"]): r for r in records}
    if ROUND4:
        for m, folder in (("e01_248","round2"),("e00_248","round2"),("ours_k","round3/ours_k")):
            rows = [json.loads(p.read_text()) for p in (Path("results/aime60_"+folder)/m).glob("*.json")]
            data[m] = {(r["dataset"],r["id"]):r for r in rows}
            assert len(data[m]) == 60
    result = {"updated": time.strftime("%F %T %Z")}
    for m, rows in data.items():
        out = result[m] = {"n": len(rows)}
        for key in ("correct", "correct16", "hit_cap", "valid_format", "new_tokens", "seconds"):
            out[key] = sum(r[key] for r in rows.values())
        for year in ("aime2025", "aime2026"):
            group = [r for (ds, _), r in rows.items() if ds == year]
            out[year] = [sum(r["correct"] for r in group), len(group)]
    pairs = [("e11_248", b) for b in METHODS] if ABLATIONS else [
        ("e11_248","mix248"), ("e11_248","bf16"), ("mix248","bf16")]
    if CONTROL:
        pairs = [(CONTROL, "mix248"), (CONTROL, "e01_248")]
    if ROUND4:
        pairs = [("e01_248","perm_e01"),("ours_k","flat_k"),("e01_seed1","mix_seed1")]
    if FREEZE or CROSS:
        pairs = []
    if CROSS and not PARTIAL and not QWEN_SEALED:
        pairs = [("qwen_e01_seed0","qwen_mix_seed0"),("qwen_abs_seed0","qwen_e01_seed0")]
    for m, b in pairs:
        ids = data[m].keys() & data[b].keys()
        diffs = [data[m][i]["correct"] - data[b][i]["correct"] for i in ids]
        w, l = diffs.count(1), diffs.count(-1)
        tail = sum(math.comb(w+l, k) for k in range(min(w,l)+1))
        result[m+"_vs_"+b] = dict(paired=len(ids), wins=w, losses=l,
                                   exact_p=min(1, 2*tail/2**(w+l)) if ids else None)
    if ABLATIONS:
        common = sorted(set.intersection(*(set(v) for v in data.values())))
        if common:
            import numpy as np
            for key in ("correct", "correct16"):
                a,b,c,d = np.array([[data[m][i][key] for i in common]
                                    for m in ("e00_248","e10_248","e01_248","e11_248")], dtype=float)
                effects = 100*np.stack([(b-a+d-c)/2, (c-a+d-b)/2, d-b-c+a], axis=1)
                out = result[key+"_effects_pp"] = {"paired":len(common)}
                out.update(zip(("decode_q","prior","interaction"), effects.mean(axis=0).tolist()))
                if len(common)==60:
                    idx = np.random.default_rng(0).integers(60, size=(10000,60))
                    out["paired_bootstrap_95"] = dict(zip(("decode_q","prior","interaction"),
                        np.percentile(effects[idx].mean(axis=1), [2.5,97.5], axis=0).T.tolist()))
    save(ROOT / "summary.json", result)
    return result


def run(method, smoke=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from cot_kvguard.models import DEEPSEEK_R1_DISTILL_LLAMA_8B, get_adapter
    from cot_kvguard.bench_datasets import load_benchmark_problems, format_problem_prompt, score_completion
    from cot_kvguard.online_paged_quant import run_batched_paged_rollout
    from cot_kvguard.kernels.runtime import kernel_backend
    from eval.aime_mix248 import make_mix248
    from eval.kvguard_policy import make_kvguard
    from cot_kvguard.presets import LONG_RANGE_CONTROL

    qwen = CROSS and method.startswith("qwen_")
    name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" if qwen else DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id
    years = [load_benchmark_problems("aime"+str(y)) for y in (2025, 2026)]
    assert all(len(y) == 30 and {int(r["id"]) for r in y} == set(range(1,31)) for y in years)
    items = [r for pair in zip(*years) for r in pair]
    if (ABLATIONS or CONTROL or ROUND4 or FREEZE or CROSS) and json.loads((ROUND1 / "manifest.json").read_text()) != items:
        raise ValueError("AIME manifest drift")
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == items
    else:
        save(manifest, items)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda().eval()
    if qwen:
        from cot_kvguard.models import ModelAdapter
        ModelAdapter(name,28,4,128).validate(model)
    else:
        get_adapter(name).validate(model)
    for m in (METHODS if smoke and not CROSS else [method]):
        seed = int(m.endswith("_seed1"))
        if CROSS:
            if m=="qwen_mix_seed0":
                pre,post,flags=make_mix248()
                suffix=pre
            else:
                prior_path=Path("results/freeze/qwen_sealed.pt" if QWEN_SEALED else
                                "results/freeze/qwen_prior.pt" if qwen else
                                "results/freeze/sealed.pt" if m.startswith("sealed") else "artifacts/offline_head_prior.pt")
                pre,suffix,post,flags=make_kvguard(model,decode_q=False,prior_path=prior_path,
                    head_prior=m!="uniform_seed1",normalize_channels=0.5 if PARTIAL else m!="qwen_abs_seed0")
        elif FREEZE:
            prior_path = Path("artifacts/offline_head_prior.pt")
            pre, suffix, post, flags = make_kvguard(model,prior_path=prior_path,decode_q=False,normalize_channels=False)
        elif ROUND4 and m != "mix_seed1":
            prior_path = ROOT/"permuted.pt" if m=="perm_e01" else Path("artifacts/offline_head_prior.pt")
            pre, suffix, post, flags = make_kvguard(model, decode_q=False, head_prior=m!="flat_k",
                                                k_only=m=="flat_k", prior_path=prior_path)
        elif CONTROL:
            if m != CONTROL:
                raise ValueError(m)
            prior_path = Path("artifacts/dist_e01.pt" if m=="dist_e01" else "artifacts/offline_head_prior.pt")
            prior_hash = hashlib.sha256(prior_path.read_bytes()).hexdigest()
            pre, suffix, post, flags = make_kvguard(model, decode_q=False, k_only=m=="ours_k", prior_path=prior_path)
        elif m in ("mix248","mix_seed1"):
            pre, post, flags = make_mix248()
            suffix = pre
        elif ABLATIONS:
            pre, suffix, post, flags = make_kvguard(model, prior_path=LONG_RANGE_CONTROL, decode_q=m[1]=="1", head_prior=m[2]=="1")
        elif m == "e11_248":
            pre, suffix, post, flags = make_kvguard(model, prior_path=LONG_RANGE_CONTROL, decode_q=True)
        else:
            pre, suffix, post, flags = None, None, None, {}
        cap = 768 if smoke else 32768
        for item in (items[:1] if smoke else items):
            if (PARTIAL or QWEN_SEALED) and (ROOT/"stop_after_item").exists():
                print("Closing exploratory queue at item boundary for kernel measurements",flush=True)
                return
            path = ROOT / m / (item["dataset"]+"_"+item["id"]+".json")
            _, prompt = format_problem_prompt(item, tok)
            ids = tok(prompt, return_tensors="pt").input_ids[0]
            meta = dict(method=m, model=name, dataset=item["dataset"], id=item["id"],
                        gold=item["gold"], seed=seed, item_seed=seed, temperature=0.6, top_p=0.95,
                        max_new_tokens=cap, batch_size=1, sink=32, page_size=128,
                        k_bits=METHODS[m][0], v_bits=METHODS[m][1], group_size=32 if m!="bf16" else None,
                        prompt_tokens=len(ids), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            if CROSS and m!="qwen_mix_seed0":
                meta.update(normalize_channels=0.5 if PARTIAL else m!="qwen_abs_seed0",decode_q=False,
                            head_prior=m!="uniform_seed1",t_cal=512,k_int8_frac=0.02,
                            v_int4_tiles=4,kc_mode="tcal_refresh",
                            prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest())
            if FREEZE:
                meta.update(normalize_channels=False,decode_q=False,head_prior=True,t_cal=512,k_int8_frac=0.02,v_int4_tiles=4,kc_mode="tcal_refresh",prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest())
                baseline=Path("results/aime60_round4/e01_seed1" if seed else "results/aime60_round2/e01_248")
                ref=json.loads((baseline/path.name).read_text())
                for key in meta.keys() & ref.keys() - {"method","max_new_tokens"}:
                    assert meta[key]==ref[key],key
            if ROUND4:
                ref = json.loads((ROUND1 / "mix248" / path.name).read_text())
                if any(ref[k]!=v for k,v in meta.items() if k not in ("method","k_bits","v_bits","seed","item_seed","max_new_tokens")):
                    raise ValueError(f"Protocol mismatch {path}")
                if m!="mix_seed1":
                    meta.update(decode_q=False, head_prior=m!="flat_k", t_cal=512, k_int8_frac=0.02,
                                prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest() if m!="flat_k" else None,
                                v_int4_tiles=0 if m=="flat_k" else 4, kc_mode="tcal_refresh")
            if CONTROL:
                ref = json.loads((ROUND1 / "mix248" / path.name).read_text())
                if any(ref[k]!=v for k,v in meta.items() if k not in ("method","k_bits","v_bits","max_new_tokens")):
                    raise ValueError(f"Protocol mismatch {path}")
                assert (meta["k_bits"]+meta["v_bits"])/2 == 2.4765625
                meta.update(decode_q=False, head_prior=True, prior_sha256=prior_hash, t_cal=512,
                            k_int8_frac=0.02, v_int4_tiles=0 if m=="ours_k" else 4, kc_mode="tcal_refresh")
            if ABLATIONS:
                reference = json.loads((ROUND1 / "e11_248" / path.name).read_text())
                if any(reference[k]!=v for k,v in meta.items() if k!="method" and not (smoke and k=="max_new_tokens")):
                    raise ValueError(f"E11 protocol mismatch {path}")
                meta.update(decode_q=m[1]=="1", head_prior=m[2]=="1", t_cal=512,
                            k_int8_frac=0.02, v_int4_tiles=4, kc_mode="tcal_refresh")
            if not smoke and path.exists():
                old = json.loads(path.read_text())
                if not all(old[k]==v for k,v in meta.items()):
                    raise ValueError(f"Protocol mismatch {path}")
                continue
            print(time.strftime("%F %T"), "smoke" if smoke else "run", path, flush=True)
            start = time.monotonic()
            with torch.inference_mode(), kernel_backend("torch"):
                r = run_batched_paged_rollout(model, tok, [ids], [len(ids)],
                    max_total_new_tokens=[cap], prefix_quant_fn=pre, suffix_quant_fn=suffix,
                    post_page_fn=post, sink=32, page_size=128, temperature=0.6, top_p=0.95,
                    seed=seed, item_seeds=[seed], **flags)[0]
            tokens = r["new_token_ids"]
            assert 0 < len(tokens) == r["total_gen_tokens"] <= cap
            if smoke:
                print("smoke ok", m, len(tokens), flush=True)
                continue
            pred, ok, valid = score_completion(item, r["new_text"])
            short = tok.decode(tokens[:16384], skip_special_tokens=True)
            pred16, ok16, valid16 = score_completion(item, short)
            save(path, dict(meta, new_tokens=len(tokens), hit_cap=len(tokens)==cap,
                            prediction=pred, correct=ok, valid_format=valid,
                            prediction16=pred16, correct16=ok16, valid_format16=valid16,
                            completion=r["new_text"], seconds=time.monotonic()-start))
            print(time.strftime("%T"), m, summarize()[m], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[1]=="smoke" or "--smoke" in sys.argv)
