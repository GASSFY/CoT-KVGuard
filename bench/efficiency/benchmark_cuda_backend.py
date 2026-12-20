"""Benchmark the native packed attention backend against FlashAttention.

This benchmark is intentionally layer-level: it does not alter the default
rollout until mixed K/V layouts are consumed by the same CUDA kernel.
"""
from __future__ import annotations
import argparse, json
import torch
from flash_attn import flash_attn_func
from cot_kvguard.packed_cache import pack_page, packed_sdpa
from cot_kvguard.kernels.cuda_backend import cuda_decode


def main():
    p=argparse.ArgumentParser(); p.add_argument('--tokens',type=int,default=512); p.add_argument('--steps',type=int,default=100); p.add_argument('--output',default='results/cuda_backend_benchmark.json'); a=p.parse_args()
    B,Hq,Hkv,D=1,32,8,128; T=a.tokens
    q=torch.randn(B,Hq,1,D,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(B,Hkv,T,D,device='cuda',dtype=torch.bfloat16); v=torch.randn_like(k)
    pk,pv=pack_page(k,2),pack_page(v,2)
    qf,kf,vf=q.to(torch.float16).transpose(1,2),k.to(torch.float16).transpose(1,2),v.to(torch.float16).transpose(1,2)
    funcs={'flash_attn':lambda:flash_attn_func(qf,kf,vf,causal=False),'packed_reference':lambda:packed_sdpa(q,pk,pv),'cuda_int2':lambda:cuda_decode(q,pk,pv)}
    result={'tokens':T,'heads_q':Hq,'heads_kv':Hkv,'head_dim':D,'rows':{}}
    for name,fn in funcs.items():
        for _ in range(10): fn()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); s=torch.cuda.Event(True);e=torch.cuda.Event(True);s.record()
        for _ in range(a.steps): fn()
        e.record();torch.cuda.synchronize()
        result['rows'][name]={'mean_ms':s.elapsed_time(e)/a.steps,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
    result['cuda_vs_flash_ratio']=result['rows']['cuda_int2']['mean_ms']/result['rows']['flash_attn']['mean_ms']
    print(json.dumps(result,indent=2)); json.dump(result,open(a.output,'w'),indent=2)

if __name__=='__main__': main()
