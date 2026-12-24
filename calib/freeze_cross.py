"""Reproduce matched quota and sensitivity controls on a second GQA model."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from calib.precision_horizon import layouts,layer
from calib.routing_audit import load_calibration_traces,save
from cot_kvguard.probe_runner import _rotary_fn_for_model

@torch.inference_mode()
def main(sealed_only=False):
    cfg=json.loads(Path('configs/offline_head_prior.json').read_text())
    name='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    rotary=_rotary_fn_for_model(model)
    prior_ids=json.loads(Path('results/aime60_round3/dist_validation.json').read_text())['train']
    target=json.loads(Path('results/precision_horizon.json').read_text())['traces']
    report=dict(model=name,calibration=prior_ids,traces={},excluded=[])
    train=[]
    for rec in load_calibration_traces(dict(cfg['dataset'],seed=0,num_samples=128)):
        id_=rec['id']
        if id_ not in prior_ids and (sealed_only or id_ not in target):continue
        p=tok.apply_chat_template([{'role':'user','content':rec['prompt']}],tokenize=False,add_generation_prompt=True)
        p=tok(p,add_special_tokens=False).input_ids
        ids=(p+tok(rec['response'],add_special_tokens=False,truncation=True,max_length=8192).input_ids)[:8192]
        if id_ in target and (len(ids)!=8192 or len(p)>512):
            report['excluded'].append(id_)
            continue
        print('trace',id_,len(ids),flush=True)
        hidden=model.model.embed_tokens(torch.tensor([ids])).cuda()
        pos=torch.arange(len(ids),device='cuda')[None]
        rope=model.model.rotary_emb.cuda()(hidden,pos)
        rows=[]
        for block in model.model.layers:
            block.cuda()
            a=block.self_attn
            h=block.input_layernorm(hidden)
            q,k=rotary(a.q_proj(h).view(1,-1,28,128).transpose(1,2),a.k_proj(h).view(1,-1,4,128).transpose(1,2),*rope)
            k=k[0]
            if id_ in prior_ids:
                t=torch.arange(1280,len(ids),16,device='cuda')[:,None]
                heads=[]
                for x,y in zip(q[0,:,1280::16].split(7),k):
                    z=(x.float()@y.float().T/128**.5).masked_fill(pos>t,-torch.inf).softmax(-1)
                    heads.append(torch.stack([(z*mask).sum(-1).mean() for mask in
                         ((pos>=32)&(pos<=t-1024),(pos>=32)&(pos<32+128*((t-32)//128)))]))
                rows.append(torch.stack(heads).cpu())
            else:
                q0=q[0,:,:len(p)].float().abs().view(4,7,len(p),128).mean((1,2))
                n=(max(0,len(p)-32)+512)//128
                early=k[:,32:32+128*n].float().reshape(4,n,128,128)
                rows.append((q[0,:,1280::16].cpu(),k.cpu(),None,q0.cpu(),(early.amax(2)-early.amin(2)).mean(1).cpu()))
            hidden=block(hidden,position_ids=pos,position_embeddings=rope,use_cache=False)
            block.cpu()
        if id_ in prior_ids:
            train.append(torch.stack(rows))
            continue
        assert len(train)==2
        prior,sealed=torch.stack(train).mean(0).unbind(-1)
        maps=layouts(rows,prior,sealed)
        vals=torch.stack([layer(row,[m[i] for m in maps.values()]) for i,row in enumerate(rows)]).mean(0)
        assert torch.isfinite(vals).all() and vals.min()>-1e-6
        out={k:v.tolist() for k,v in zip(maps,vals)}
        out['rotated']=vals[5:].mean(0).tolist()
        report['traces'][id_]=out
        save(Path('results/freeze/qwen_horizon.json'),report)
    if sealed_only:
        assert len(train)==2
        prior,sealed=torch.stack(train).mean(0).unbind(-1)
        root=Path("results/freeze")
        original=torch.load(root/"qwen_prior.pt",map_location="cpu",weights_only=True)
        assert original["metadata"]["trace_ids"]==prior_ids
        torch.testing.assert_close(prior,original["head_prior"].cpu(),atol=1e-5,rtol=1e-4)
        assert sealed.shape==(28,4) and torch.isfinite(sealed).all() and sealed.min()>=0 and sealed.max()<=1.00001
        temp=root/"qwen_sealed.tmp"
        torch.save(dict(head_prior=sealed.contiguous(),metadata=dict(model=name,trace_ids=prior_ids,kind="all_sealed")),temp)
        temp.replace(root/"qwen_sealed.pt")
        return
    assert len(report['traces'])+len(report['excluded'])==12 and report['traces']
    torch.save(dict(head_prior=prior,metadata=dict(model=name,trace_ids=prior_ids)), 'results/freeze/qwen_prior.pt')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--sealed-only",action="store_true")
    main(parser.parse_args().sealed_only)
