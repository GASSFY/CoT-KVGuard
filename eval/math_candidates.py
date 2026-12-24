"""Paired MATH-100 extensions. Original three methods are read only."""
import sys, time, json, os, hashlib
from pathlib import Path
from eval.llama_baseline import NAME, ROOT, SRC, MAN, sha, path, problems, save, cap_for, LCB

OUT=ROOT.parent/'math_candidates'
DS='math500'


def tasks(tok,method,extra,ds,items,out):
    from cot_kvguard.bench_datasets import format_problem_prompt
    assert len(items)==len({r["id"] for r in items})==len(MAN[ds])
    for r in items:
        prompt=format_problem_prompt(r,tok)[1]
        ids=tok(prompt,return_tensors='pt').input_ids[0]
        shared=dict(model=NAME,dataset=ds,id=r['id'],gold=r['gold'],prompt_tokens=len(ids),
                    prompt_sha256=sha(prompt),seed=1,item_seed=1,batch_size=1,temperature=.6,
                    top_p=.95,max_new_tokens=cap_for(ds),sink=32,page_size=128)
        for m in SRC:
            old=json.loads(path(m,ds,r['id']).read_text())
            assert all(old[k]==v for k,v in shared.items()),(m,r['id'])
        dst=out/method/f"{ds}_{r['id']}.json"
        meta=dict(shared,method=method,**extra)
        if dst.exists():
            old=json.loads(dst.read_text())
            assert all(old[k]==v for k,v in meta.items())
        else:
            yield dst,meta,ids,r


def setup(method):
    import torch
    from cot_kvguard.cot_kvguard import make_kivi_online_fns
    if method=='kitty61':
        from eval.kitty_matched import make_kitty,check,SOURCE
        quant=make_kitty()
        check(quant)
        extra=dict(k_bits=2.953125,v_bits=2,group_size=128,boost=61,
                   source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),offset_dtype='int32')
    elif method=='kivi3':
        quant,_,_=make_kivi_online_fns(3,32)
        extra=dict(k_bits=3,v_bits=3,group_size=32)
    else:
        raise ValueError(method)
    return quant,extra


def generate(methods,datasets,out):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from cot_kvguard.kernels.runtime import kernel_backend
    from cot_kvguard.bench_datasets import score_completion
    from cot_kvguard.online_paged_quant import run_batched_paged_rollout
    tok=AutoTokenizer.from_pretrained(NAME)
    configs={m:setup(m) for m in methods}
    data=problems()
    todo=[]
    for ds in datasets:
        by_method=[list(tasks(tok,m,configs[m][1],ds,data[ds],out)) for m in methods]
        print(ds,'pending',dict(zip(methods,map(len,by_method))),flush=True)
        order={r['id']:i for i,r in enumerate(data[ds])}
        todo.extend(sorted((t for q in by_method for t in q),key=lambda t:order[t[1]['id']]))
    if not todo:return
    model=AutoModelForCausalLM.from_pretrained(NAME,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    for dst,meta,ids,r in todo:
        if (out/'pause').exists():return
        quant=configs[meta['method']][0]
        cap=meta['max_new_tokens']
        start=time.monotonic()
        save(out/'status.json',dict(state='running',worker=os.getpid(),time=time.strftime('%F %T'),current=str(dst)))
        print(time.strftime('%F %T'),'start',dst,flush=True)
        with torch.inference_mode(),kernel_backend('torch'):
            y=run_batched_paged_rollout(model,tok,[ids],[len(ids)],max_total_new_tokens=[cap],
                prefix_quant_fn=quant,suffix_quant_fn=quant,sink=32,page_size=128,
                temperature=.6,top_p=.95,seed=1,item_seeds=[1])[0]
        n=y['total_gen_tokens']
        assert 0<n==len(y['new_token_ids'])<=cap
        pred,ok,valid=score_completion(r,y['new_text']) if r['task']!='code' else (None,None,None)
        save(dst,dict(meta,completion=y['new_text'],new_tokens=n,hit_cap=n==cap,
                      seconds=time.monotonic()-start,prediction=pred,correct=ok,valid_format=valid,
                      needs_judge=meta['dataset'] in (DS,LCB),gpu=torch.cuda.get_device_name()))
        print(time.strftime('%F %T'),'saved',dst,n,flush=True)
    save(out/'status.json',dict(state='generated',methods=methods,time=time.strftime('%F %T')))


def report(methods):
    from eval.llama_scores import grade
    lines=['# DeepSeek-R1-Distill-Llama-8B · MATH-100',time.strftime('%F %T CST'),
           '', '每行仅比较该候选已完成的相同题目。seed 1，生成上限 16384。',
           '', '|候选|进度|候选答对|BF16|MixKVQ|Ours|候选独对 / Ours 独对|触顶|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    total=0
    for method in methods:
        rows=[]
        for r in MAN[DS]:
            f=OUT/method/f"math500_{r['id']}.json"
            if not f.exists():continue
            score=OUT/'scores'/method/f.name
            if not score.exists():
                record=json.loads(f.read_text())
                save(score,dict(grade(record),prompt_sha256=record['prompt_sha256'],hit_cap=record['hit_cap']))
            a=json.loads(score.read_text())
            b=[json.loads((ROOT/'scores'/'seed1'/m/f.name).read_text()) for m in SRC]
            assert all(x['prompt_sha256']==a['prompt_sha256'] for x in b)
            rows.append([a['correct'],*[x['correct'] for x in b],a['correct'] and not b[-1]['correct'],
                         b[-1]['correct'] and not a['correct'],a['hit_cap']])
        total+=len(rows)
        c=[sum(col) for col in zip(*rows)] if rows else [0]*7
        lines.append(f'|{method}|{len(rows)}/100|{c[0]}|{c[1]}|{c[2]}|{c[3]}|{c[4]} / {c[5]}|{c[6]}|')
    tmp=OUT/'progress.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'progress.md')
    return total==100*len(methods)


if __name__=='__main__':
    if sys.argv[1]=='scores':
        while not report(sys.argv[2:]):time.sleep(20)
    else:generate([sys.argv[1]],[DS],OUT)
