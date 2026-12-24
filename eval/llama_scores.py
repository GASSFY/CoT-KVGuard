"""CPU scoring sidecar. Counts only shared, scored items in each table column."""
import json, time, sys, traceback, fcntl
from pathlib import Path
from functools import lru_cache
from eval.llama_baseline import ROOT, MAN, LCB, SRC, path, save, sha, SEED0, cap_for
from cot_kvguard.bench_datasets import extract_code, answers_equal
from eval.lcb_local import judge

@lru_cache(maxsize=1)
def code_rows():
    from huggingface_hub import hf_hub_download
    rows={}
    selected={x['id']:x for x in MAN[LCB]}
    for shard in ('test5.jsonl','test6.jsonl'):
        file=hf_hub_download('livecodebench/code_generation_lite',shard,repo_type='dataset',local_files_only=True)
        with open(file) as stream:
            for x in map(json.loads,stream):
                key=str(x['question_id'])
                if key in selected and selected[key]['shard']==shard:
                    assert sha(x['question_content'])==selected[key]['question_sha256']
                    rows[key]=x
    assert len(rows)==100
    return rows


def equivalent(gold,pred):
    if not pred:return False
    if answers_equal(gold,pred):return True
    from math_verify import parse, verify
    return bool(verify(parse('$'+gold+'$'),parse('$'+pred+'$')))


def grade(record):
    ds=record['dataset']
    if ds=='math500':
        return dict(correct=equivalent(record['gold'],record['prediction']),judge='normalized exact or Math-Verify 0.9.0')
    if ds==LCB:
        ok,n=judge(extract_code(record['completion']),code_rows()[record['id']])
        return dict(correct=ok,cases_run=n,judge='local isolated Python 3.10, 6 CPU seconds per case')
    return dict(correct=record['correct'],judge='shared rollout scorer')


def update():
    scored={m:{} for m in SRC}
    prompts={}
    generated=0
    for ds,items in MAN.items():
        for item in items:
            for m in SRC:
                src=path(m,ds,item['id'])
                if not src.exists():continue
                generated+=1
                dst=ROOT/'scores'/src.relative_to(ROOT)
                if not dst.exists():
                    rec=json.loads(src.read_text())
                    assert (rec['method'],rec['dataset'],rec['id'])==(m,ds,item['id'])
                    assert rec['seed']==rec['item_seed']==1
                    assert rec['max_new_tokens']==cap_for(ds)
                    data=grade(rec)
                    save(dst,dict(data,prompt_sha256=rec['prompt_sha256'],hit_cap=rec['hit_cap']))
                data=json.loads(dst.read_text())
                key=(ds,item['id'])
                assert prompts.setdefault(key,data['prompt_sha256'])==data['prompt_sha256']
                scored[m][key]=data
    shared=set.intersection(*(set(s) for s in scored.values()))
    lines=['# DeepSeek-R1-Distill-Llama-8B', '',
        time.strftime('%F %T CST')+f' · 已有 {generated}/1080 条记录（含复用的 120 条），仅比较三组均已判分的题。','',
        '|方法|AIME 25–26|MATH|GPQA-D|LCB|宏平均|','|---|---:|---:|---:|---:|---:|']
    for m,label in zip(SRC,['BF16','MixKVQ 复现','Ours 一阶全历史先验']):
        cells=[]
        scores=[]
        for group in [('aime2025','aime2026'),('math500',),('gpqa_diamond',),(LCB,)]:
            keys=[k for k in shared if k[0] in group]
            n=len(keys)
            correct=sum(scored[m][k]['correct'] for k in keys)
            cells.append(f'{correct}/{n}' if n else '—')
            if n==sum(len(MAN[d]) for d in group):scores.append(correct/n)
        avg=f'{sum(scores)*25:.2f}%' if len(scores)==4 else '—'
        lines.append('|'+label+'|'+'|'.join(cells)+'|'+avg+'|')
    lines+=['','四项统一 seed 和 item_seed 为 1，batch 1，温度 0.6，top-p 0.95。AIME 完整 60 题，32K 上限，曾用于方法开发。其他三列各 100 题，16384 上限。MATH 使用数学等价判分，代码使用本地隔离测试。','',
            '混合精度按封存区数据位计，均为 2.4765625 bit。平均分仅在全部四列完成后计算。']
    lines+=['','## AIME 2025–2026 已有双种子对照','',
            '主表仅用 Seed 1。Seed 0 仅作补充对照。','',
            '|方法|Seed 0|Seed 1|双种子平均|','|---|---:|---:|---:|']
    for m,label in zip(SRC,['BF16','MixKVQ 复现','Ours 一阶全历史先验']):
        names=[path(m,d,x['id']) for d in ('aime2025','aime2026') for x in MAN[d]]
        first=[json.loads((Path('results')/SEED0[m]/f.name).read_text()) for f in names]
        a=sum(r['correct'] for r in first)
        if not all(f.exists() for f in names):
            n=sum(f.exists() for f in names)
            lines.append(f'|{label}|{a}/60|已完成 {n}/60|—|')
            continue
        other=[json.loads(f.read_text()) for f in names]
        for r,t in zip(first,other):
            assert r['seed']==0 and t['seed']==1 and t['item_seed']==1
            assert all(r.get(k)==t.get(k) for k in ('model','prompt_sha256','gold','max_new_tokens','temperature','top_p','k_bits','v_bits','prior_sha256'))
        b=sum(r['correct'] for r in other)
        lines.append(f'|{label}|{a}/60|{b}/60|{(a+b)/120:.2%}|')
    tmp=ROOT/'progress.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(ROOT/'progress.md')
    return len(shared)==360


if __name__=='__main__':
    lock=(ROOT/'score.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            if update() or '--once' in sys.argv:break
        except Exception:
            traceback.print_exc()
            if '--once' in sys.argv:raise
        time.sleep(60)
