"""Same-trajectory descriptive tests; resample trajectories, never individual heads."""
import numpy as np
import json
from pathlib import Path

def main(qwen=False):
    layers,heads=(28,4) if qwen else (32,8)
    read=lambda name:json.loads(Path('results/'+name+'.json').read_text())
    d=read('freeze/qwen_series' if qwen else 'demand_series')
    a=read('freeze/qwen_horizon' if qwen else 'precision_horizon')['traces']
    print('n',len(d))
    assert d.keys()==a.keys() and len(d)==12
    idx=np.random.default_rng(42).integers(12,size=(10000,12))
    def report(name,x):
        print(name, 'mean',x.mean(),'positive',sum(x>0),'CI',np.percentile(x[idx].mean(1),[2.5,97.5]))
    series=np.array(list(d.values()))
    g=series.reshape(12,layers,heads,2,32,2).mean(-2)
    Path("results/freeze/qwen_drift.json" if qwen else "results/demand_drift.json").write_text(json.dumps(dict(zip(d,g.tolist()))))
    blocked=series.reshape(12,layers,heads,2,2,32).mean(-1)
    assert g.shape==(12,layers,heads,2,2)
    def pick(x):return np.argsort(x,axis=2)[:,:,-2:]
    def value(x,y):return np.take_along_axis(y,pick(x),axis=2).mean((1,2,3))
    for i in (0,1):
        test=g[:,:,:,i,::-1]
        same=value(g[:,:,:,i],test)
        cross=value(g[:,:,:,1-i],test)
        print('window',i,'in-window, other, random',same.mean(),cross.mean(),test.mean())
        report('matched minus cross',same-cross)
        def overlap(x,y):
            return (pick(x)[:,:,:,None,:]==pick(y)[:,:,None,:,:]).sum((2,3)).mean((1,2))/2
        print('overlap same vs cross',overlap(g[:,:,:,i],test).mean(),overlap(g[:,:,:,1-i],test).mean())
    for i in (0,1):
        test=blocked[:,:,:,i,::-1]
        same=value(blocked[:,:,:,i],test)
        cross=value(blocked[:,:,:,1-i],test)
        print('blocked',i,'in-window, other',same.mean(),cross.mean())
        report('blocked matched minus cross',same-cross)
        print('blocked overlap same vs cross',overlap(blocked[:,:,:,i],test).mean(),overlap(blocked[:,:,:,1-i],test).mean())
    from cot_kvguard.presets import load_sealed_prior, SEALED_PRIOR, QWEN_SEALED_PRIOR
    prior=load_sealed_prior(QWEN_SEALED_PRIOR if qwen else SEALED_PRIOR).numpy()
    w=.3+.7*np.sqrt(prior/prior.mean())
    test=blocked[:,:,:,1,::-1]
    early=blocked[:,:,:,0]
    adj=value(early*w[None,:,:,None],test)
    print('late from early with all-sealed prior vs without',adj.mean(),value(early,test).mean())
    report('fixed calibration added to early gain',adj-value(early,test))
    table={k:np.array([v[k] for v in a.values()]) for k in next(iter(a.values()))}
    for k in ['e01','flat']:
        rel=1-table['sealed']/table[k]
        report(k+' same pages late minus early relative reduction pp',100*(rel[:,5]-rel[:,4]))
    rotated=1-table['e01']/table['rotated']
    report('long-range E01 vs rotated, late minus early pp',100*(rotated[:,5]-rotated[:,4]))
    print('long-range controls: absolute vs e01 reduction',1-table['absolute'].mean(0)/table['e01'].mean(0))
    print('absolute vs raw reduction',1-table['absolute'].mean(0)/table['raw'].mean(0))
if __name__=='__main__':
    import sys
    main('--qwen' in sys.argv)
