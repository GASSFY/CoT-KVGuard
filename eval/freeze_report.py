"""Paired full-history and long-range control comparisons. Recompute without touching checkpoints."""
import json
from pathlib import Path
import numpy as np

root=Path("results/freeze")
def load(name):
    return {p.stem:json.loads(p.read_text()) for p in (Path('results')/name).glob('*.json')}
def compare(label,a,b):
    ids=sorted(a.keys()&b.keys())
    if not ids:
        print(label,'pending')
        return
    for i in ids:
        for key in ('prompt_sha256','gold','model','item_seed','temperature','top_p','max_new_tokens','group_size'):
            assert a[i][key]==b[i][key],(i,key)
    v=np.array([[int(t[i]['correct']) for t in [a,b]] for i in ids])
    x=v[:,0]-v[:,1]
    print(label,len(ids),'/60',v.sum(0),'wins/losses',sum(x>0),sum(x<0))
    if len(ids)==60:
        idx=np.random.default_rng(42).integers(60,size=(10000,60))
        print('difference pp',round(100*x.mean(),2),'paired 95%',np.percentile(x[idx].mean(1)*100,[2.5,97.5]))
def main():
    for seed in [0,1]:
        e=load('aime60_round2/e01_248' if seed==0 else 'aime60_round4/e01_seed1')
        for path in ['absolute/abs','cross/sealed','cross/uniform']:
            if path=='cross/uniform' and not seed:continue
            compare(f'{path} seed {seed} vs long-range E01',load(f'freeze/{path}_seed{seed}'),e)
        compare(f'half seed {seed} vs long-range E01',load(f'freeze/partial/half_seed{seed}'),e)
    for base in ['e01','mix']:
        compare('Qwen sealed vs '+base,load('freeze/qwen_sealed/qwen_sealed_seed0'),load(f'freeze/cross/qwen_{base}_seed0'))
        compare('Qwen half vs '+base,load('freeze/partial/qwen_half_seed0'),load(f'freeze/cross/qwen_{base}_seed0'))
    for base in ['mix','abs']:
        compare('Qwen long-range E01 vs '+base,load('freeze/cross/qwen_e01_seed0'),load(f'freeze/cross/qwen_{base}_seed0'))
    for path in [Path('results/precision_horizon.json'),root/'qwen_horizon.json']:
        v=list(json.loads(path.read_text())['traces'].values())
        print(path,len(v))
        for k in ['e01','flat','sealed','rotated','absolute','raw']:
            vals=np.array([t[k] for t in v])
            print(k,'total/early-cohort/late-cohort KL',vals.mean(0)[[0,4,5]])
    for path in sorted(root.glob("stream*.json")):
        r=json.loads(path.read_text())
        if r['layers']!=32:continue
        for row in r['rows']:
            print(path.name,row['context'],row['mode'],{k:round(v,3) for k,v in row['medians'].items()})
if __name__=='__main__':main()
