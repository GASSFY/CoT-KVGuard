"""Full real-model requests, including prefill, policy, sampling and cleanup."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.kernels.runtime import kernel_backend
from cot_kvguard.models import DEEPSEEK_R1_DISTILL_LLAMA_8B,get_adapter
from cot_kvguard.offline_prior import load_prior_artifact
from cot_kvguard.online_paged_quant import run_batched_paged_rollout
from cot_kvguard.presets import sweet_271
from cot_kvguard.probe_runner import compute_wo_channel_norms
from .benchmark_fake_quant import make_prompt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--context-lengths',type=int,nargs='+',default=[2048])
    p.add_argument('--decode-tokens',type=int,default=640)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--backend',choices=['triton','triton_split','triton_graph'],default='triton')
    p.add_argument('--output',default='results/optimized_rollout.json')
    a=p.parse_args()
    torch.manual_seed(0)
    mid=DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id
    tok=AutoTokenizer.from_pretrained(mid,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(mid,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
    get_adapter(mid).validate(model)
    path=Path('artifacts/offline_head_prior.pt')
    prior,_=load_prior_artifact(path)
    wo=compute_wo_channel_norms(model)
    quant,post,flags=make_online_policy_fns(sweet_271(),wo,prior)
    # Fixed requested work, even if the synthetic prompt generates EOS.
    tok.eos_token_id=None
    result=dict(model=mid,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                prior_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                decode_tokens=a.decode_tokens,steps=a.steps,backend=a.backend,rows=[])
    for t in a.context_lengths:
        ids=make_prompt(tok,t)
        def run(backend):
            with kernel_backend(backend):
                return run_batched_paged_rollout(model,tok,[ids],[t],max_total_new_tokens=[a.decode_tokens],
                    prefix_quant_fn=quant,suffix_quant_fn=quant,post_page_fn=post,sink=32,page_size=128,
                    temperature=0.0,top_p=1.0,seed=0,item_seeds=[0],**flags)[0]
        for backend in ('torch',a.backend):
            print(f'warmup {t=} {backend=}',flush=True)
            run(backend)
        samples={b:[] for b in ('torch',a.backend)};outputs={};memory={}
        for i in range(a.steps):
            for backend in (('torch',a.backend) if i%2==0 else (a.backend,'torch')):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                out=run(backend)
                torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                assert len(out['new_token_ids'])==a.decode_tokens
                samples[backend].append(ms);outputs[backend]=out['new_token_ids']
                memory[backend]=torch.cuda.max_memory_allocated()/2**20
                print(f'{t=} {backend=} {ms=:.2f}',flush=True)
        med={b:statistics.median(s) for b,s in samples.items()}
        row=dict(context=t,samples_ms=samples,median_ms=med,speedup=med['torch']/med[a.backend],
                 peak_allocated_mib=memory,identical_tokens=outputs['torch']==outputs[a.backend],
                 token_agreement=sum(x==y for x,y in zip(outputs['torch'],outputs[a.backend]))/a.decode_tokens,
                 outputs=outputs)
        result['rows'].append(row)
        Path(a.output).parent.mkdir(parents=True,exist_ok=True)
        Path(a.output).write_text(json.dumps(result,indent=2))
        print({k:v for k,v in row.items() if k!='outputs'},flush=True)

if __name__=='__main__':main()
