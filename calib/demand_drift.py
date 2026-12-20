"""Post-hoc local marginal utility test. Same eight reasoning pages, equal-cost upgrades."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from calib.routing_audit import quantize_k_by_level_map, load_calibration_traces,save
from cot_kvguard.probe_runner import _rotary_fn_for_model

@torch.inference_mode()
def main(qwen=False):
    cfg=json.loads(Path('configs/offline_head_prior.json').read_text())
    if qwen:cfg['model']='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'
    nh,ng=(4,7) if qwen else (8,4)
    chosen=json.loads(Path('results/precision_horizon.json').read_text())['traces']
    assert len(chosen)==12
    tok=AutoTokenizer.from_pretrained(cfg['model'])
    model=AutoModelForCausalLM.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    rotary=_rotary_fn_for_model(model)
    pos=torch.arange(8192,device='cuda')[None]
    t=torch.cat([torch.arange(start,start+1024,16,device='cuda') for start in [2112,7168]])
    mask=pos>t[:,None]
    out={}
    for rec in load_calibration_traces(dict(cfg['dataset'],seed=0,num_samples=128)):
        if rec['id'] not in chosen: continue
        p=tok.apply_chat_template([{'role':'user','content':rec['prompt']}],tokenize=False,add_generation_prompt=True)
        p=tok(p,add_special_tokens=False).input_ids
        ids=(p+tok(rec['response'],add_special_tokens=False,truncation=True,max_length=8192).input_ids)[:8192]
        assert len(ids)==8192 and len(p)<=512
        hidden=model.model.embed_tokens(torch.tensor([ids],device='cuda'))
        rope=model.model.rotary_emb(hidden,pos)
        rows=[]
        for layer in model.model.layers:
            a=layer.self_attn
            h=layer.input_layernorm(hidden)
            q,k=rotary(a.q_proj(h).view(1,-1,nh*ng,128).transpose(1,2),a.k_proj(h).view(1,-1,nh,128).transpose(1,2),*rope)
            q=q[0].float().view(nh,ng,8192,128)
            k=k[0]
            n=(max(0,len(p)-32)+512)//128
            pages=k[:,32:32+128*n].float().reshape(nh,n,128,128)
            score=q[:,:,:len(p)].abs().mean((1,2))*(pages.amax(2)-pages.amin(2)).mean(1)
            ranks=score.argsort(-1,descending=True).argsort(-1).cpu().numpy()
            x=q[:,:,t].flatten(1,2)/128**.5
            z=(x@k.float().transpose(1,2)).view(nh,ng,128,-1).masked_fill(mask,-torch.inf)
            p0=z.softmax(-1)[...,1056:2080]
            cohort=k[:,1056:2080].contiguous()
            def error(count):
                approx=quantize_k_by_level_map(cohort[None],(ranks<count).astype('int64'),32)[0]
                v=(x@(approx.float()-cohort.float()).transpose(1,2)).view_as(p0)
                return (torch.log1p((p0*v.expm1()).sum(-1))-(p0*v).sum(-1)).mean(1)
            gain=(error(24)-error(32)).view(nh,2,64)
            rows.append(gain)
            hidden=layer(hidden,position_ids=pos,position_embeddings=rope,use_cache=False)
        result=torch.stack(rows).cpu()
        assert torch.isfinite(result).all()
        out[rec['id']]=result.tolist()
        print(rec['id'],flush=True)
        save(Path('results/freeze/qwen_series.json' if qwen else 'results/demand_series.json'),out)
    assert len(out)==12
if __name__=='__main__':
    import sys
    main('--qwen' in sys.argv)
