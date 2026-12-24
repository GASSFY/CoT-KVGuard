"""Concentration of bits above INT2. Heads ranked by mean raw channel score pre-allocation."""
import torch
from pathlib import Path
from cot_kvguard.cot_kvguard import build_k_level_map
from cot_kvguard.presets import load_sealed_prior, LONG_RANGE_CONTROL
from cot_kvguard.offline_prior import load_prior_artifact
from eval.aime_round1 import save
from calib.routing_audit import quota_map

def main():
    packs=torch.load("../KV-try/results/effectiveness/ref_packs_24.pt",mmap=True,map_location='cpu',weights_only=False)
    prior=load_sealed_prior()
    control,_=load_prior_artifact(LONG_RANGE_CONTROL)
    w=.3+.7*(prior[...,None]/(prior.mean()+1e-8)).sqrt()
    out={}
    for r in packs:
        if 'aime' in r['trace_id'].lower(): continue
        data=r['oracle']
        n=(max(0,r['prompt_len']-32)+512)//128
        q=data['prompt_abs_q']
        kr=data['page_k_range'][:,:n].mean(1)
        raw=q.float()*kr.float()
        top=raw.mean(-1).flatten().topk(64).indices
        layout=lambda h:build_k_level_map(q,kr,kh_mode='offline_prior',offline_head_prior=h,target_k_bits=2.453125)
        e=layout(prior)
        maps={'sealed':e,'long_range':layout(control),'flat':layout(torch.ones_like(prior)),'raw':quota_map(raw,e),'absolute':quota_map(raw*w,e)}
        out[r['trace_id']]={}
        for key,m in maps.items():
            b=torch.tensor([0.,2.,6.])[torch.from_numpy(m)].sum(-1).flatten()
            assert b.sum()==14848
            p=b/b.sum()
            out[r['trace_id']][key]=dict(top_raw=float(p[top].sum()),top_alloc=float(p.topk(64).values.sum()),effective_heads=float(1/p.square().sum()),
                max_layer_bits=int((2 << m).sum((1,2)).max()),fraction_changed_vs_sealed=float((m!=e).mean()))
    save(Path('results/system/sealed_248/precision_concentration.json'),out)
    for k in maps:
        print(k,{s:round(sum(v[k][s] for v in out.values())/len(out),5) for s in next(iter(out.values()))[k]})
if __name__=='__main__': main()
