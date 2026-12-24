"""Frozen s1K replay. Hold per-layer tier counts fixed while rotating head quotas."""
import json
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from calib.routing_audit import capture, alternatives, quota_map, build_k_level_map, quantize_k_by_level_map, load_prior_artifact, load_calibration_traces, save, ROOT

def layouts(stats,prior,sealed):
    q,r=[torch.stack([s[i] for s in stats]) for i in (3,4)]
    raw=q*r
    def layout(m):
        return build_k_level_map(q,r,kh_mode="offline_prior",offline_head_prior=m,target_k_bits=2.453125)
    # Historical shifts permute the long-range E01 layout. Keep sealed separate.
    e=layout(prior)
    w=.3+.7*(prior[...,None]/(prior.mean()+1e-8)).sqrt()
    out=dict(e01=e,flat=layout(torch.ones_like(prior)),sealed=layout(sealed),
             raw=quota_map(raw,e),absolute=quota_map(raw*w,e))
    order=np.argsort(-raw.numpy(),axis=-1)
    for shift in range(1,e.shape[1]):
        target=np.roll(np.sort(e,axis=-1)[...,::-1],shift,axis=1)
        result=np.empty_like(e)
        np.put_along_axis(result,order,target,axis=-1)
        assert np.array_equal(np.sort(result),np.roll(np.sort(e),shift,axis=1))
        out['shift'+str(shift)]=result
    return out

def layer(row,levels):
    heads=row[1].shape[0]
    group=row[0].shape[0]//heads
    q=row[0][:,::4].cuda().float().view(heads,group,-1,128)/128**.5
    k=row[1].cuda()
    t=torch.arange(1280,8192,64,device='cuda')
    j=torch.arange(8192,device='cuda')
    x=q.flatten(1,2)
    z=(x@k.float().transpose(1,2)).view(heads,group,len(t),-1).masked_fill(j>t[:,None],-torch.inf)
    p=z.softmax(-1)
    sealed=(j>=32)&(j<32+128*((t[:,None]-32)//128))
    cohort=(j>=1056)&(j<2080)
    early=(t>=2112)&(t<3136)
    late=t>=7168
    rows=[]
    for m in levels:
        kh=quantize_k_by_level_map(k[None,:,32:],m,32)[0]
        d=torch.zeros_like(k,dtype=torch.float)
        d[:,32:]=kh.float()-k[:,32:].float()
        delta=(x@d.transpose(1,2)).view_as(z)
        vals=[]
        for mask in (sealed,sealed&cohort):
            v=delta*mask
            kl=(torch.logsumexp(z+v,-1)-torch.logsumexp(z,-1)-(p*v).sum(-1)).mean((0,1))
            vals.extend([kl.mean(),kl[early].mean(),kl[late].mean()])
        rows.append(torch.stack(vals))
    return torch.stack(rows).cpu()

@torch.inference_mode()
def main():
    cfg=json.loads(Path("configs/offline_head_prior.json").read_text())
    prior,meta=load_prior_artifact(cfg["output"])
    tok=AutoTokenizer.from_pretrained(cfg["model"])
    model=AutoModelForCausalLM.from_pretrained(cfg["model"],torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval()
    exclude=set().union(*(json.loads((ROOT/f).read_text())["traces"] for f in ["ranking.json","replicate.json"]))
    norm=lambda s: ''.join(s.lower().split())
    questions={norm(x["prompt"]) for x in json.loads(Path("results/aime60_round1/manifest.json").read_text())}
    train=[]
    report=dict(metrics=['all','early','late','cohort_all','cohort_early','cohort_late'],traces={})
    for r in load_calibration_traces(dict(cfg["dataset"],seed=0,num_samples=128)):
        if r["id"] in exclude or norm(r['prompt']) in questions: continue
        prompt=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
        p=tok(prompt,add_special_tokens=False).input_ids
        ids=(p+tok(r['response'],add_special_tokens=False,truncation=True,max_length=8192).input_ids)[:8192]
        if r["id"] in meta["trace_ids"]:
            train.append(alternatives(capture(model,torch.tensor([ids[:len(ids)//32*32]]),len(p)))[...,1])
            continue
        if len(ids)!=8192 or len(p)>512: continue
        assert len(train)==2
        print('trace',r['id'],flush=True)
        stats=capture(model,torch.tensor([ids]),len(p))
        maps=layouts(stats,prior,torch.stack(train).mean(0))
        vals=torch.stack([layer(row,[m[i] for m in maps.values()]) for i,row in enumerate(stats)]).mean(0)
        assert torch.isfinite(vals).all() and vals.min()>-1e-6
        out={k:v.tolist() for k,v in zip(maps,vals)}
        out['rotated']=vals[5:].mean(0).tolist()
        report['traces'][r['id']]=out
        save(Path('results/precision_horizon.json'),report)
        if len(report['traces'])==12: break
    assert len(report['traces'])==12
if __name__=='__main__': main()
