"""Numerical regression gate: strides, ties, streams, and cached-prefill causality."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from cot_kvguard.kernels.runtime import kernel_backend
from cot_kvguard.quant_ops import fake_quant_last_dim
from cot_kvguard.cot_kvguard import quantize_k_by_level_map,quantize_v_tile32,precompute_wo_sorted_blocks
from cot_kvguard.online_paged_quant import _fast_sdpa_gqa_forward


def main():
    rows=[]
    for seed in range(5):
        torch.manual_seed(seed)
        x=torch.randn(2,8,192,128,device='cuda',dtype=torch.bfloat16)[:,:,32:160]
        if seed==1:x.fill_(0.5)
        if seed==2:x.mul_(1e-7)
        levels=np.random.default_rng(seed).integers(0,4,(8,128))
        wo=torch.rand(1,8,128);perm,inv,wb=precompute_wo_sorted_blocks(wo)
        funcs={'mixed_k':lambda:quantize_k_by_level_map(x,levels)}
        for bits in (2,4,8):
            funcs[f'last_{bits}']=lambda bits=bits:fake_quant_last_dim(x,bits)
        for tiles in (1,4,15):
            funcs[f'v_{tiles}']=lambda tiles=tiles:quantize_v_tile32(x[:1],wo[0],perm[0],inv[0],wb[0],vp_mode='write_payload',n_int4_tiles=tiles)
        for name,fn in funcs.items():
            ref=fn()
            with kernel_backend('triton'):got=fn()
            err=(ref-got).abs().max().item()
            assert err==0,(seed,name,err)
            rows.append(dict(seed=seed,op=name,max_abs=err))
    # CPU/reference and accelerated entry points must use suffix causal masking.
    q=torch.randn(1,4,7,128,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,2,23,128,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
    mask=torch.arange(23,device='cuda')[None,:] <= torch.arange(16,23,device='cuda')[:,None]
    ref=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=True).transpose(1,2)
    module=SimpleNamespace(training=False)
    for backend in ('torch','triton'):
        with kernel_backend(backend):got,_=_fast_sdpa_gqa_forward(module,q,k,v,None)
        assert torch.equal(ref,got)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),kernel_backend('triton_split'):
        got,_=_fast_sdpa_gqa_forward(module,q[:,:,-1:].contiguous(),k,v,None)
        ref=F.scaled_dot_product_attention(q[:,:,-1:],k,v,enable_gqa=True).transpose(1,2)
        err=(ref-got).abs().max()
    stream.synchronize()
    assert err.item()<=0.015625
    from cot_kvguard.kernels.split_decode import split_decode
    q = torch.randn(1, 32, 1, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(1, 8, 512, 128, device='cuda', dtype=q.dtype)
    v = torch.randn_like(k)
    valid = torch.empty((), device='cuda', dtype=torch.int32)
    for length in (1, 63, 64, 65, 129, 511):
        valid.fill_(length)
        got = split_decode(q, k, v, valid_length=valid)
        ref = F.scaled_dot_product_attention(q, k[:, :, :length], v[:, :, :length], enable_gqa=True)
        error = (ref - got).abs().max().item()
        assert error <= 0.015625, (length, error)
        rows.append(dict(op='dynamic_length',length=length,max_abs=error))
    Path('results/optimized_kernel_gate.json').write_text(json.dumps(dict(pass_gate=True,rows=rows,stream_max_abs=err.item()),indent=2))
    print('PASS: exact mixed K/V quantization, cached-prefill causality, non-default stream')

if __name__=='__main__':main()
