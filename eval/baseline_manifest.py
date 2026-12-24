"""Build local evaluation IDs without loading models or executing code submissions."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
from cot_kvguard.bench_datasets import load_benchmark_problems
from cot_kvguard.offline_prior import load_calibration_traces


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def normalized(s):
    return ''.join(s.lower().split())


def main():
    cfg = json.loads(Path('configs/offline_head_prior.json').read_text())
    cal = load_calibration_traces(dict(cfg['dataset'],seed=0,num_samples=128))
    used = {normalized(x['prompt']) for x in cal if x['id'] in ('439','621')}
    assert len(used)==2
    old = json.loads(Path('results/aime60_round1/manifest.json').read_text())
    order = json.loads(Path('data/gpqa_freeze_order.json').read_text())
    out = {}
    for name,n in [('aime2024',30),('aime2025',30),('aime2026',30),('gpqa_diamond',198),('math500',500)]:
        rows = load_benchmark_problems(name,limit=n)
        assert len(rows)==len(set(r['id'] for r in rows))==n
        if name in ('aime2025','aime2026'):
            assert rows==[r for r in old if r['dataset']==name]
        if name=='gpqa_diamond':
            by_id={r['id']:r for r in rows}
            rows=[by_id[x['id']] for x in order]
            assert len(set(x['id'] for x in order))==n and len(rows)==n
            assert all(sha(r['prompt'])==x['prompt_sha256'] for r,x in zip(rows,order))
        out[name]=[dict(id=r['id'],prompt_sha256=sha(r['prompt']),gold_sha256=sha(r['gold'])) for r in rows]
        print(name,len(rows),'exact calibration overlap',sum(normalized(r['prompt']) in used for r in rows))
    code=[]
    dates=[]
    for shard in ('test5.jsonl','test6.jsonl'):
        path=Path(hf_hub_download('livecodebench/code_generation_lite',shard,repo_type='dataset',local_files_only=True))
        with path.open() as f:
            for line in f:
                x=json.loads(line)
                date=x['contest_date'][:10]
                dates.append(date)
                if '2025-01-01'<=date<='2025-04-06':
                    code.append(dict(shard=shard,id=str(x['question_id']),date=date,question_sha256=sha(x['question_content'])))
    print('LCB',len(dates),min(dates),max(dates),'selected',len(code),'unique',len({x['id'] for x in code}))
    assert len(code)==len({x['id'] for x in code})==182
    out['livecodebench_20250101_20250406']=code
    dest=Path('results/baseline/manifest.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(out,indent=2)+'\n'
    if dest.exists():
        assert dest.read_text()==data, 'Baseline manifest drift'
    else:
        dest.write_text(data)


if __name__=='__main__':
    main()
