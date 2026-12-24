"""Fixed 100-item cap. Run after eval.baseline_manifest, before scoring."""
import json
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from eval.baseline_manifest import sha


def sample(name, rows, strata):
    # Systematic sample with a reproducible offset after shuffling within strata.
    n = len(rows)
    # The date strings are fixed sampling salts. Changing them changes the test set.
    rank = lambda r: sha('kvguard-20261221/'+name+'/'+r['id'])
    ordered = sorted(rows, key=lambda r: (strata[r['id']], rank(r)))
    offset = int(sha('offset-20261221/'+name),16) % n
    chosen = [ordered[(i*n+offset)//100] for i in range(100)]
    assert len({r['id'] for r in chosen}) == 100
    print(name,Counter(strata[r['id']][0] for r in chosen))
    return sorted(chosen,key=lambda r: sha('order/'+rank(r)))


def main():
    full = json.loads(Path('results/baseline/manifest.json').read_text())
    sub = {k:full[k] for k in ('aime2025','aime2026')}
    order = json.loads(Path('data/gpqa_freeze_order.json').read_text())
    sub['gpqa_diamond'] = full['gpqa_diamond'][:100]
    assert all((a['id'],a['prompt_sha256'])==(b['id'],b['prompt_sha256'])
               for a,b in zip(sub['gpqa_diamond'],order[:100],strict=True))
    math = load_dataset('HuggingFaceH4/MATH-500',split='test')
    strata = {}
    for r,x in zip(full['math500'],math,strict=True):
        assert r['prompt_sha256']==sha(x['problem'])
        strata[r['id']] = (x['level'],x['subject'])
    sub['math500'] = sample('math500',full['math500'],strata)
    name = 'livecodebench_20250101_20250406'
    strata = {}
    for shard in ('test5.jsonl','test6.jsonl'):
        path=hf_hub_download('livecodebench/code_generation_lite',shard,repo_type='dataset',local_files_only=True)
        with open(path) as f:
            for r in map(json.loads,f):
                if '2025-01-01'<=r['contest_date'][:10]<='2025-04-06':
                    strata[str(r['question_id'])]=(r['difficulty'],r['platform'])
    assert len(strata)==len(full[name])==182
    sub[name]=sample(name,full[name],strata)
    assert [len({r['id'] for r in group}) for group in sub.values()]==[30,30,100,100,100]
    dst=Path('data/baseline_100.json')
    content=json.dumps(sub,indent=2)+'\n'
    if dst.exists():
        assert dst.read_text()==content, 'Subset drift'
    else:
        dst.write_text(content)
    print(sha(content))


if __name__=='__main__':
    main()
