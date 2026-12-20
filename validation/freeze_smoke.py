"""Test Qwen GQA, prompt formatting, calibration and first post-calibration page."""
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from cot_kvguard.bench_datasets import format_problem_prompt
from cot_kvguard.online_paged_quant import run_batched_paged_rollout
from eval.aime_mix248 import make_mix248
from cot_kvguard.presets import sweet_271
from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.probe_runner import compute_wo_channel_norms
from cot_kvguard.offline_prior import load_prior_artifact
from dataclasses import replace

@torch.inference_mode()
def main():
    name='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    model.model.layers=model.model.layers[:2]
    model.config.num_hidden_layers=2
    model.cuda().eval()
    prior,_=load_prior_artifact('results/freeze/qwen_prior.pt')
    norms=compute_wo_channel_norms(model)
    item=json.loads(Path('results/aime60_round1/manifest.json').read_text())[0]
    ids=tok(format_problem_prompt(item,tok)[1],return_tensors='pt').input_ids[0]
    tok.eos_token_id=None
    for m in ['mix','e01','absolute']:
        if m=='mix':
            pre,post,flags=make_mix248()
        else:
            cfg=replace(sweet_271(),k_target_bits=2.453125,normalize_channels=m=='e01')
            pre,post,flags=make_online_policy_fns(cfg,norms,prior[:2],use_decode_q=False)
        y=run_batched_paged_rollout(model,tok,[ids],[len(ids)],max_total_new_tokens=[660],
              prefix_quant_fn=pre,suffix_quant_fn=pre,post_page_fn=post,sink=32,page_size=128,
              temperature=.6,top_p=.95,seed=0,item_seeds=[0],**flags)[0]
        assert y['total_gen_tokens']==660
        print(m,'ok',flush=True)
if __name__=='__main__':main()
