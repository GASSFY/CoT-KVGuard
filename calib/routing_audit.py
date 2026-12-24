"""Frozen BF16 trajectories. Exact attention KL chain rule, not an accuracy proxy."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calib.aime_distortion import capture
from cot_kvguard.cot_kvguard import build_k_level_map, quantize_k_by_level_map
from cot_kvguard.presets import load_sealed_prior
from cot_kvguard.offline_prior import load_calibration_traces, load_prior_artifact
from eval.aime_round1 import save

ROOT = Path("results/aime60_round4")


def decompose(logits, delta, far):
    # Q = softmax(logits + delta); KL(P||Q) = log E_P exp(delta) - E_P delta.
    lp = logits.log_softmax(-1)
    lq = (logits + delta).log_softmax(-1)
    p = lp.exp()
    change = (lp - lq).nan_to_num()
    terms = []
    gate = 0
    for mask in (far, ~far):
        logratio = (lp.masked_fill(~mask,-torch.inf).logsumexp(-1)
                    - lq.masked_fill(~mask,-torch.inf).logsumexp(-1))
        pm = p * mask
        gate = gate + pm.sum(-1) * logratio
        terms.append((pm * (change - logratio[...,None])).sum(-1))
    total = (p * change).sum(-1)
    return torch.stack([total,gate,*terms],-1)


def measure(row, maps):
    q,k = row[0][:,::4].cuda().float(),row[1].cuda()
    pos = torch.arange(1280,k.shape[1],64,device="cuda")[:,None]
    keys = torch.arange(k.shape[1],device="cuda")[None,:]
    sealed = (keys>=32) & (keys<32+128*((pos-32)//128))
    far = (keys>=32) & (pos-keys>=1024)
    results = []
    for lvl in maps:
        qk = k.clone()
        qk[:,32:] = quantize_k_by_level_map(k[None,:,32:],lvl,32)[0]
        diff = qk.float() - k.float()
        heads = []
        for h in range(8):
            x = q[4*h:4*h+4] / 128**0.5
            logits = (x @ k[h].float().T).masked_fill(keys>pos,-torch.inf)
            delta = (x @ diff[h].T) * sealed
            heads.append(decompose(logits,delta,far).mean((0,1)))
        results.append(torch.stack(heads))
    return torch.stack(results).cpu()


def alternatives(stats):
    rows = []
    for q,k,*_ in stats:
        t = torch.arange(1280,k.shape[1],16,device="cuda")[:,None]
        j = torch.arange(k.shape[1],device="cuda")[None,:]
        sealed = (j>=32)&(j<32+128*((t-32)//128))
        far = (j>=32)&(t-j>=1024)
        heads = []
        for qi,ki in zip(q.split(4),k):
            z = qi.cuda().float() @ ki.cuda().float().T / 128**.5
            p = z.masked_fill(j>t,-torch.inf).softmax(-1)
            heads.append(torch.stack([(p*mask).sum(-1).mean()
                                     for mask in (far,sealed,sealed&~far,j>=32)]))
        rows.append(torch.stack(heads).cpu())
    return torch.stack(rows)


def quota_map(score, reference):
    """Keep the exact bit histogram and replace only the ranking."""
    import numpy as np
    order = np.argsort(-score.flatten().numpy())
    result = np.empty_like(reference)
    result.flat[order] = np.sort(reference.flatten())[::-1]
    return result


@torch.inference_mode()
def main(controls=False, ranking=False, replicate=False):
    torch.cuda.set_per_process_memory_fraction(.18)
    cfg = json.loads(Path("configs/offline_head_prior.json").read_text())
    prior,_ = load_prior_artifact(cfg["output"])
    perm,_ = load_prior_artifact(ROOT/"permuted.pt")
    dist,_ = load_prior_artifact("artifacts/dist_e01.pt")
    flat = torch.ones_like(prior)
    conditions = {"sealed":load_sealed_prior(), "flat":flat, "mass":prior, "permuted":perm,
                  "layer_mean":prior.mean(1,keepdim=True).expand_as(prior),
                  "dist":dist, "flat_highK":flat, "mass_highK":prior}
    old = json.loads(Path("results/aime60_round3/dist_validation.json").read_text())
    excluded = set(old["train"]+old["heldout"])
    norm = lambda s: "".join(s.lower().split())
    questions = {norm(x["prompt"]) for x in json.loads(Path("results/aime60_round1/manifest.json").read_text())}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"],torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").eval()
    out = {"metrics":["total","routing","within_far","within_rest"],"traces":{}}
    if ranking:
        # Reproduce the original long-range ranking controls without relabeling them.
        conditions = {"mass":prior}
    train = []
    for r in load_calibration_traces(dict(cfg["dataset"],seed=0,num_samples=128)):
        calibrate = controls and r["id"] in old["train"]
        skip = r["id"] not in old["heldout"] if replicate else r["id"] in excluded
        if not calibrate and (skip or norm(r["prompt"]) in questions):
            continue
        prompt = tokenizer.apply_chat_template([{"role":"user","content":r["prompt"]}],
                                                tokenize=False,add_generation_prompt=True)
        p = tokenizer(prompt,add_special_tokens=False).input_ids
        ids = (p+tokenizer(r["response"],add_special_tokens=False).input_ids)[:8192]
        ids = ids[:len(ids)//32*32]
        if len(ids)<max(2048,len(p)+1024) or (not replicate and (len(ids)<4096 or len(p)>768)):
            continue
        print("audit",r["id"],len(ids),flush=True)
        stats = capture(model,torch.tensor([ids]),len(p))
        if calibrate:
            train.append(alternatives(stats))
            if len(train)==2:
                h = torch.stack(train).mean(0)
                out["correlation"] = torch.corrcoef(torch.stack([prior.flatten(),h[...,0].flatten()]))[0,1].item()
                conditions = dict(zip(["far_replay","sealed","recent_sealed","non_sink"],h.unbind(-1)))
                conditions["mass"] = prior
                conditions["flat"] = flat
            continue
        if controls:
            assert len(train)==2
        q0,kr = [torch.stack([s[i] for s in stats]) for i in (3,4)]
        maps = [build_k_level_map(q0,kr,kh_mode="offline_prior",offline_head_prior=h,
                target_k_bits=2.953125 if name.endswith("highK") else 2.453125)
                for name,h in conditions.items()]
        names = list(conditions)
        if ranking:
            raw = q0*kr
            u = raw/(raw.mean(-1,keepdim=True)+1e-8)
            m = prior[...,None]/(prior.mean()+1e-8)
            w = .3+.7*m.sqrt()
            assert (quota_map(w*u,maps[0])==maps[0]).all()
            for name,score in [("raw",raw),("raw_mass",raw*w),("linear",u*(.3+.7*m)),
                               ("no_floor",u*m.sqrt()),("range_only",w*kr/(kr.mean(-1,keepdim=True)+1e-8))]:
                names.append(name)
                maps.append(quota_map(score,maps[0]))
        scores = torch.stack([measure(s,[m[i] for m in maps]) for i,s in enumerate(stats)])
        assert torch.isfinite(scores).all()
        assert (scores[...,0]-scores[...,1:].sum(-1)).abs().max()<1e-5
        means = scores.mean((0,2))
        out["traces"][r["id"]] = dict(zip(names,means.tolist()))
        file = "ranking.json" if ranking else "controls.json" if controls else "routing.json"
        save(ROOT/("replicate.json" if replicate else file),out)
        print(means,flush=True)
        if len(out["traces"])==(6 if replicate else 8):
            break
    assert len(out["traces"])==(6 if replicate else 8)


if __name__=="__main__":
    import sys
    main("--controls" in sys.argv, "--ranking" in sys.argv or "--replicate" in sys.argv,
         "--replicate" in sys.argv)
