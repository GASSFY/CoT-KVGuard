"""Extend the two MATH candidates on the remaining seed-1 manifest."""
import json
import sys
import time
from eval.math_candidates import generate, OUT as MATH
from eval.llama_baseline import ROOT, LCB, MAN, SRC, save, cap_for

OUT = ROOT.parent / 'extra_candidates'
METHODS = ('kitty61', 'kivi3')
GROUPS = {'AIME 25–26': ('aime2025','aime2026'), 'GPQA-D': ('gpqa_diamond',), 'LCB': (LCB,)}
DATASETS = sum(GROUPS.values(), ())


def report():
    from eval.llama_scores import grade
    lines = ['# DeepSeek-R1-Distill-Llama-8B · seed 1', time.strftime('%F %T CST'),
             '', '各行按已判分的同一批题目统计答对数。未完成的行仅供跟踪进度。', '',
             '|数据集|方法|已判分|答对|BF16|MixKVQ|Ours|触顶|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    done = True
    for label, datasets in {**GROUPS, 'MATH': ('math500',)}.items():
        root = MATH if label=='MATH' else OUT
        for method in METHODS:
            rows = []
            size = sum(len(MAN[d]) for d in datasets)
            for ds in datasets:
                for item in MAN[ds]:
                    f = root/method/f"{ds}_{item['id']}.json"
                    if not f.exists():
                        continue
                    score = root/'scores'/method/f.name
                    if not score.exists():
                        assert root==OUT
                        rec = json.loads(f.read_text())
                        assert (rec['method'],rec['dataset'],rec['id'])==(method,ds,item['id'])
                        assert rec['seed']==rec['item_seed']==1 and rec['max_new_tokens']==cap_for(ds)
                        save(score,dict(grade(rec),prompt_sha256=rec['prompt_sha256'],hit_cap=rec['hit_cap']))
                    a = json.loads(score.read_text())
                    b = [json.loads((ROOT/'scores'/'seed1'/m/f.name).read_text()) for m in SRC]
                    assert all(x['prompt_sha256']==a['prompt_sha256'] for x in b)
                    rows.append([a['correct'],*[x['correct'] for x in b],a['hit_cap']])
            done &= len(rows)==size
            counts = '|'.join(str(sum(c)) for c in zip(*rows)) if rows else '—|—|—|—|—'
            lines.append(f'|{label}|{method}|{len(rows)}/{size}|{counts}|')
    tmp = OUT/'progress.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'progress.md')
    return done


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='scores':
        while not report():
            time.sleep(20)
    elif sys.argv[1]=='generate':
        generate(METHODS,DATASETS,OUT)
