"""Non-AIME retrospective check: who receives the K bits that survive a K->V transfer?"""
from pathlib import Path
import torch

from cot_kvguard.cot_kvguard import build_k_level_map
from cot_kvguard.offline_prior import load_prior_artifact
from eval.aime_round1 import save

ROOT = Path("results/aime60_round4")


def main():
    packs = torch.load("../KV-try/results/effectiveness/ref_packs_24.pt", mmap=True,
                       map_location="cpu", weights_only=False)
    mass,_ = load_prior_artifact("artifacts/offline_head_prior.pt")
    perm,_ = load_prior_artifact(ROOT/"permuted.pt")
    priors = {"flat": torch.ones_like(mass), "perm":perm, "mass":mass,
              "layer":mass.mean(1,keepdim=True).expand_as(mass)}
    report = {}
    draws = []
    rng = torch.Generator().manual_seed(18122026)
    for _ in range(100):
        rows = []
        for layer in mass:
            while True:
                idx = torch.randperm(len(layer), generator=rng)
                if (idx!=torch.arange(len(layer))).all():
                    break
            rows.append(layer[idx])
        draws.append(torch.stack(rows))
    null = []
    for r in packs:
        if "aime" in r["trace_id"].lower():
            continue
        oracle = r["oracle"]
        # Count attention to a page only after its first 1024 post-seal positions.
        pages = (max(0,r["prompt_len"]-32)+512)//128
        q = oracle["prompt_abs_q"]
        kr = oracle["page_k_range"][:,:pages].mean(1)
        reads = oracle["token_future_attn"].sum(-1)
        early = oracle["stage1k_group_attn"].sum(-1)
        far = (reads-early)[:,pages:].clamp_min(0).sum(1)
        assert far.sum()>0 and (reads-early).min()>-0.01
        values = []
        for h in draws:
            level = build_k_level_map(q,kr,kh_mode="offline_prior",
                                      target_k_bits=2.453125,offline_head_prior=h)
            b = torch.tensor([2.,4.,8.])[torch.from_numpy(level)].mean(-1)
            values.append(float((far*b).sum()/far.sum()))
        null.append(values)
        vals = {}
        for tag,p in priors.items():
            layouts = []
            for bits in (2.453125,2.953125):
                levels = build_k_level_map(q,kr,kh_mode="offline_prior",target_k_bits=bits,offline_head_prior=p)
                layouts.append(torch.tensor([2.,4.,8.])[torch.from_numpy(levels)])
            low,high = layouts
            assert (low<=high).all() and (high-low).sum()==16384
            kept = low.mean(-1)
            loss = (high-low).mean(-1)
            vals[tag] = dict(far_read_bits=float((far*kept).sum()/far.sum()),
                             far_read_loss=float((far*loss).sum()/far.sum()),
                             first_1k_bits=float((early[:,pages:]*kept[:,None]).sum()/early[:,pages:].sum()))
        report[r["trace_id"]] = vals
    save(ROOT/"transfer.json",report)
    means = torch.tensor(null).double().mean(0)
    save(ROOT/"derangements.json",dict(seed=18122026,trace_ids=list(report),rows=null,
                                      mean_by_draw=means.tolist()))
    print("100 derangements",means.min(),means.mean(),means.max())
    for tag in priors:
        print(tag, len(report), {k:sum(row[tag][k] for row in report.values())/len(report)
                                for k in next(iter(report.values()))[tag]})


if __name__=="__main__":
    main()
