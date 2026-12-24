"""Paired, single-GPU Llama benchmark with per-item atomic checkpoints."""
import json, time, hashlib, fcntl, os
from pathlib import Path
from eval.aime_round1 import save
from cot_kvguard.presets import SEALED_PRIOR as PRIOR

ROOT=Path('results/baseline/llama')
NAME='deepseek-ai/DeepSeek-R1-Distill-Llama-8B'
SEED0={'bf16':'aime60_round1/bf16','mix248':'aime60_round1/mix248','sealed_seed1':'freeze/cross/sealed_seed0'}
SRC={'bf16':None,'mix248':'aime60_round4/mix_seed1','sealed_seed1':'freeze/cross/sealed_seed1'}
BITS={'bf16':(16,16),'mix248':(2.953125,2),'sealed_seed1':(2.453125,2.5)}
LCB='livecodebench_20250101_20250406'
MAN=json.loads(Path('data/baseline_100.json').read_text())
def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()
def cap_for(ds):
    return 32768 if ds in ("aime2025","aime2026") else 16384

def path(method,ds,id_):
    return ROOT/'seed1'/method/f'{ds}_{id_}.json'

def problems():
    from cot_kvguard.bench_datasets import load_benchmark_problems, _adapt_lcb_row
    from huggingface_hub import hf_hub_download
    data={}
    for ds,items in MAN.items():
        if ds==LCB:
            byid={}
            for shard in sorted({i['shard'] for i in items}):
                src=hf_hub_download('livecodebench/code_generation_lite',shard,repo_type='dataset',local_files_only=True)
                with open(src) as f:
                    for row in map(json.loads,f):
                        byid[(shard,str(row['question_id']))]=row
        else:
            byid={r['id']:r for r in load_benchmark_problems(ds,limit=500)}
        data[ds]=[]
        for i in items:
            if ds==LCB:
                row=byid[i['shard'],i['id']]
                assert sha(row['question_content'])==i['question_sha256']
                # Prompt only. The judge reads tests separately.
                r=_adapt_lcb_row(dict(row,public_test_cases='[]',private_test_cases='[]'),0)
                r.update(dataset=ds,gold=None)
            else:
                r=byid[i['id']]
                assert sha(r['prompt'])==i['prompt_sha256'] and sha(r['gold'])==i['gold_sha256']
                if ds=='math500':
                    r=dict(r,prompt='Solve the following mathematics problem carefully.\n'+r['prompt'])
            data[ds].append(r)
    return data

def prepare(tok):
    from cot_kvguard.bench_datasets import format_problem_prompt
    data=problems()
    prior_sha=hashlib.sha256(PRIOR.read_bytes()).hexdigest()
    tasks={}
    for ds,items in data.items():
        tasks[ds]=[]
        for r in items:
            prompt=format_problem_prompt(r,tok)[1]
            ids=tok(prompt,return_tensors='pt').input_ids[0]
            assert len(ids)>32,(ds,r['id'])
            cap=cap_for(ds)
            for m in SRC:
                meta=dict(method=m,model=NAME,dataset=ds,id=r['id'],gold=r['gold'],seed=1,item_seed=1,
                    temperature=.6,top_p=.95,max_new_tokens=cap,batch_size=1,sink=32,page_size=128,
                    k_bits=BITS[m][0],v_bits=BITS[m][1],group_size=None if m=='bf16' else 32,
                    prompt_tokens=len(ids),prompt_sha256=sha(prompt))
                if m=='sealed_seed1':
                    meta.update(normalize_channels=True,decode_q=False,head_prior=True,t_cal=512,
                        k_int8_frac=.02,v_int4_tiles=4,kc_mode='tcal_refresh',prior_sha256=prior_sha)
                dst=path(m,ds,r['id'])
                src=Path('results')/SRC[m]/dst.name if ds.startswith('aime') and SRC[m] else None
                if src or dst.exists():
                    old=json.loads((dst if dst.exists() else src).read_text())
                    if not dst.exists() and m=='mix248':
                        assert old['method']=='mix_seed1'
                        old=dict(old,source_method=old['method'],method=m)
                    for key,value in meta.items():
                        assert old[key]==value,(src,key,old[key],value)
                    if not dst.exists():
                        save(dst,dict(old,reused_from=str(src)))
                    continue
                tasks[ds].append((dst,meta,ids,r))
    print('pending', {ds:len(q) for ds,q in tasks.items()},flush=True)
    assert set(tasks)=={'aime2025','aime2026','math500','gpqa_diamond',LCB}
    yield from tasks['aime2025']
    yield from tasks['aime2026']
    for start in range(0,100,32):
        for ds in ('gpqa_diamond','math500',LCB):
            subset={x['id'] for x in MAN[ds][start:start+32]}
            yield from (task for task in tasks[ds] if task[3]['id'] in subset)

def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from cot_kvguard.models import get_adapter
    from cot_kvguard.online_paged_quant import run_batched_paged_rollout
    from cot_kvguard.bench_datasets import score_completion
    from cot_kvguard.kernels.runtime import kernel_backend
    from eval.aime_mix248 import make_mix248
    from eval.kvguard_policy import make_kvguard
    ROOT.mkdir(exist_ok=True,parents=True)
    lock=(ROOT/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tok=AutoTokenizer.from_pretrained(NAME)
    todo=list(prepare(tok))
    if not todo:
        save(ROOT/'status.json',dict(state='generated',time=time.strftime('%F %T')))
        return
    model=AutoModelForCausalLM.from_pretrained(NAME,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    get_adapter(NAME).validate(model)
    mix,post,flags=make_mix248()
    methods={'bf16':(None,None,None,{}),'mix248':(mix,mix,post,flags),
             'sealed_seed1':make_kvguard(model,decode_q=False,prior_path=PRIOR,head_prior=True,normalize_channels=True)}
    for dst,meta,ids,r in todo:
        if (ROOT/'pause').exists():return
        assert meta['seed']==meta['item_seed']==1
        print(time.strftime('%F %T'),'start',dst,'seed=1 item_seed=1', 'max_new_tokens=',meta['max_new_tokens'],flush=True)
        save(ROOT/'status.json',dict(state='running',worker=os.getpid(),time=time.strftime('%F %T'),current=str(dst),max_new_tokens=meta['max_new_tokens'],item_seed=meta['item_seed']))
        pre,suffix,post,flags=methods[meta['method']]
        cap=meta['max_new_tokens']
        start=time.monotonic()
        with torch.inference_mode(),kernel_backend('torch'):
            y=run_batched_paged_rollout(model,tok,[ids],[len(ids)],max_total_new_tokens=[cap],
                prefix_quant_fn=pre,suffix_quant_fn=suffix,post_page_fn=post,sink=32,page_size=128,
                temperature=.6,top_p=.95,seed=meta["seed"],item_seeds=[meta["item_seed"]],**flags)[0]
        n=y['total_gen_tokens']
        assert 0<n==len(y['new_token_ids'])<=cap
        text=y['new_text']
        pred,ok,valid=score_completion(r,text) if r['task']!='code' else (None,None,None)
        save(dst,dict(meta,completion=text,new_tokens=n,hit_cap=n==cap,seconds=time.monotonic()-start,
                      prediction=pred,correct=ok,valid_format=valid,needs_judge=r['dataset'] in (LCB,'math500')))
        print(time.strftime('%F %T'),'saved',dst,n,ok,flush=True)
    save(ROOT/'status.json',dict(state='generated',time=time.strftime('%F %T')))

if __name__=='__main__':main()
