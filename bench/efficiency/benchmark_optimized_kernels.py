"""Correctness and warmed CUDA-event/graph benchmarks of optimized kernels."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from triton.testing import do_bench, do_bench_cudagraph
from cot_kvguard.kernels.runtime import kernel_backend
from cot_kvguard.kernels.split_decode import split_decode
from cot_kvguard.kernels.packed_decode import fused_decode
from cot_kvguard.kernels.cuda_backend import cuda_decode
from cot_kvguard.packed_cache import pack_page,packed_sdpa
from cot_kvguard.cot_kvguard import quantize_k_by_level_map,quantize_v_tile32,precompute_wo_sorted_blocks
from cot_kvguard.quant_ops import fake_quant_last_dim


def main():
    torch.manual_seed(17)
    rows=[]
    for b,t in [(1,8),(2,129),(1,512),(1,2048),(1,8192)]:
        q=torch.randn(b,32,1,128,device='cuda',dtype=torch.bfloat16)
        buf=torch.randn(b,8,t+128,128,device='cuda',dtype=q.dtype)
        k=buf[:,:,:t];v=torch.randn_like(buf)[:,:,:t]
        ref=F.scaled_dot_product_attention(q,k,v,enable_gqa=True)
        for size in [64,128,256]:
            fn=lambda:split_decode(q,k,v,split_size=size)
            got=fn();err=(got-ref).abs().max().item()
            assert err<=0.015625,(b,t,err)
            rows.append(dict(kind='bf16',b=b,t=t,split=size,max_abs=err,graph_ms=do_bench_cudagraph(fn)))
        rows.append(dict(kind='sdpa',b=b,t=t,graph_ms=do_bench_cudagraph(lambda:F.scaled_dot_product_attention(q,k,v,enable_gqa=True))))
        for bits in [2,4]:
            pk,pv=pack_page(k,bits),pack_page(v,bits)
            ref=packed_sdpa(q,pk,pv).squeeze(2)
            fn=lambda:fused_decode(q,pk,pv)
            err=(fn()-ref).abs().max().item();assert err<=0.015625,(b,t,bits,err)
            row=dict(kind='packed',b=b,t=t,bits=bits,max_abs=err,graph_ms=do_bench_cudagraph(fn))
            if b==1 and bits==2:
                row['old_cuda_graph_ms']=do_bench_cudagraph(lambda:cuda_decode(q.contiguous(),pk,pv))
            rows.append(row)
        print(rows[-3:],flush=True)
    x=torch.randn(1,8,256,128,device='cuda',dtype=torch.bfloat16)[:,:,32:160]
    levels=np.random.default_rng(0).integers(0,4,(8,128))
    wo=torch.rand(1,8,128);perm,inv,wb=precompute_wo_sorted_blocks(wo)
    funcs={'k_mixed':lambda:quantize_k_by_level_map(x,levels),
           'v_tile':lambda:quantize_v_tile32(x,wo[0],perm[0],inv[0],wb[0],vp_mode='write_payload',n_int4_tiles=4)}
    for bits in [2,4,8]:
        funcs[f'affine_{bits}']=lambda bits=bits:fake_quant_last_dim(x,bits)
    for name,fn in funcs.items():
        ref=fn();old=do_bench(fn)
        with kernel_backend('triton'):
            got=fn();new=do_bench(fn)
        err=(ref-got).abs().max().item();assert err==0,(name,err)
        rows.append(dict(kind=name,max_abs=err,torch_ms=old,triton_ms=new))
    Path('results/optimized_kernels.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
