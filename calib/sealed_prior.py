"""Build the main all-sealed prior using the same traces as the long-range control."""
import torch,json
from pathlib import Path
from calib.routing_audit import (AutoModelForCausalLM,AutoTokenizer,load_prior_artifact,
                                 alternatives,load_calibration_traces,capture)

@torch.inference_mode()
def main():
    cfg=json.loads(Path("configs/offline_head_prior.json").read_text())
    prior,meta=load_prior_artifact(cfg['output'])
    tok=AutoTokenizer.from_pretrained(cfg['model'])
    model=AutoModelForCausalLM.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval()
    train=[]
    for r in load_calibration_traces(dict(cfg['dataset'],seed=0,num_samples=128)):
        if r['id'] not in meta['trace_ids']:continue
        prompt=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
        p=tok(prompt,add_special_tokens=False).input_ids
        ids=(p+tok(r['response'],add_special_tokens=False).input_ids)[:8192]
        train.append(alternatives(capture(model,torch.tensor([ids[:len(ids)//32*32]]),len(p))))
    assert len(train)==2
    m=torch.stack(train).mean(0)
    assert torch.corrcoef(torch.stack((m[...,0].flatten(),prior.flatten())))[0,1]>.999
    Path("results/freeze").mkdir(parents=True, exist_ok=True)
    torch.save(dict(head_prior=m[...,1],metadata=dict(model=cfg['model'],trace_ids=meta['trace_ids'],kind='all_sealed')),
               'results/freeze/sealed.pt')
if __name__=='__main__':main()
