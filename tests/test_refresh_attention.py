"""Attention against actual rollout policy before/at/after refresh."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch
from bench.efficiency.refresh_stream import RefreshCache
from bench.efficiency.policy_bridge import prompt_abs_q
from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.presets import sweet_271


@torch.inference_mode()
def check(start, h, g, alpha):
    n = 2
    prior, norms = torch.rand(n,h), torch.rand(n,h,128)
    cache = RefreshCache(norms,prior,start,start+800,alpha,4)
    cache.begin()
    rand = lambda *shape: torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    q = rand(n,h*g,start,128)
    k,v = [rand(n,h,cache.boundary+257,128) for _ in range(2)]
    for i in range(n):
        cache.prefill(i,q[i:i+1],k[i,:,:start],v[i,:,:start])
    cfg = replace(sweet_271(),k_target_bits=2.453125,normalize_channels=alpha)
    quant,post,_ = make_online_policy_fns(cfg,norms,prior,use_decode_q=False)
    state = SimpleNamespace(extra={},prompt_len=start,left_pad=0,
        prompt_abs_q=torch.stack([prompt_abs_q(x[None],h) for x in q]))
    ref = SimpleNamespace(layers=[SimpleNamespace(keys=x[None].clone(),values=y[None].clone())
                                   for x,y in zip(k,v)])
    err = []
    for page,end in enumerate(range(160,cache.boundary+257,128)):
        span = slice(end-128,end)
        for i,layer in enumerate(ref.layers):
            kh,vh = quant(i,page,k[i:i+1,:,span],v[i:i+1,:,span],state)
            layer.keys[:,:,span].copy_(kh)
            layer.values[:,:,span].copy_(vh)
        post(ref,0,page,32,128,state)
        if end>start:
            cache.s.k[:,:,32:].copy_(k[:,:,span])
            cache.s.v[:,:,32:].copy_(v[:,:,span])
            cache.seal(end)
        if end<start:
            continue
        if end>=cache.boundary:
            np.testing.assert_array_equal(cache.levels,state.extra['cal_k_map'])
        for i,layer in enumerate(ref.layers):
            cache.s.k[i,:,32].copy_(k[i,:,end])
            cache.s.v[i,:,32].copy_(v[i,:,end])
            query=rand(1,h*g,1,128)
            args=(cache.ptr,cache.boundary) if end<cache.boundary else ()
            a=cache.s.attention(i,query,torch.tensor(end+1,dtype=torch.int32,device='cuda'),*args)
            b=torch.nn.functional.scaled_dot_product_attention(query,
                layer.keys[:,:,:end+1],layer.values[:,:,:end+1],enable_gqa=True)
            if (a-b).abs().max()>.005: print("mismatch",start,h,alpha,end,i,flush=True)
            torch.testing.assert_close(a,b,atol=.005,rtol=.01)
            err.append(float((a-b).abs().max()))
    print(start,h,g,alpha,len(err),'checks, max abs',max(err),flush=True)


if __name__=='__main__':
    torch.manual_seed(342)
    for h,g in [(8,4),(4,7)]:
        for alpha in [1.,.5]:
            for start in [101,2080]:
                check(start,h,g,alpha)
