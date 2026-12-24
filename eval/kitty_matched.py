"""Kitty 61/128 boost variant. Official packer plus BF16 reconstruction for accuracy."""
from pathlib import Path
import importlib.util
import torch

BOOST = 61
SOURCE = Path(__file__).resolve().parents[2]/'Kitty/src/kitty/kvcache/kernels/kitty_quant_pack.py'


def make_kitty():
    fixed = Path('results/baseline/math_candidates/kitty_pack_i32.py')
    # The upstream uint8 sparse index wraps when multiplied by 32 bytes.
    old = 'dense_sparse_idx[None, :] * K_STRIDE_D'
    src = SOURCE.read_text()
    assert src.count(old)==1
    fixed.parent.mkdir(parents=True,exist_ok=True)
    fixed.write_text(src.replace(old,'dense_sparse_idx[None, :].to(tl.int32) * K_STRIDE_D'))
    spec = importlib.util.spec_from_file_location('kitty_quant_pack', fixed)
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    shifts = torch.arange(0, 8, 2, device='cuda', dtype=torch.uint8)
    page = torch.zeros((1, 1), dtype=torch.long, device='cuda')

    def unpack(x):
        return ((x.unsqueeze(-1) >> shifts) & 3).flatten(-2)

    def quant(l, p, k, v, st):
        b,h,t,d = k.shape
        assert (b,t,d)==(1,128,128) and k.shape==v.shape
        stride = (128+BOOST)*32+128
        kb = torch.empty((1,h*stride), device=k.device,dtype=torch.uint8)
        vb = torch.empty((1,h*4096), device=k.device,dtype=torch.uint8)
        km = torch.empty((1,h,128,2), device=k.device,dtype=torch.float16)
        vm = torch.empty_like(km)
        pack.quantize_pack_k(k,0,1,page,0,kb,km,128,BOOST)
        pack.quantize_pack_v(v,0,1,page,0,vb,vm,128)
        raw = kb.view(1,h,stride)
        lo = raw[:,:,:4096].view(1,h,128,32)
        hi = raw[:,:,4096:-128].view(1,h,BOOST,32)
        idx = raw[:,:,-128:].long()
        extra = hi.gather(2,idx.clamp_max(BOOST-1).unsqueeze(-1).expand_as(lo))
        codes = unpack(lo) | ((unpack(extra) << 2) * (idx < BOOST).unsqueeze(-1))
        kh = codes.float()*km[...,0,None].float()+km[...,1,None].float()
        vh = unpack(vb.view(1,h,128,32)).float()*vm[...,0,None].float()+vm[...,1,None].float()
        return kh.transpose(-1,-2).to(k.dtype), vh.to(v.dtype)
    return quant


def check(quant):
    gen=torch.Generator(device='cuda').manual_seed(2026)
    for h in [4,8]:
        k,v=[torch.randn(1,h,128,128,device='cuda',generator=gen) for _ in range(2)]
        k[...,0]=0
        v[:,:,0,:]=1
        x,y=quant(0,0,k,v,None)
        scores=k.abs().mean(-2)
        levels=torch.full_like(scores,3).scatter_(-1,scores.topk(BOOST).indices,15)
        for src,out,limit in [(k.transpose(-1,-2),x.transpose(-1,-2),levels[...,None]),(v,y,3)]:
            mn=src.amin(-1,keepdim=True)
            step=((src.amax(-1,keepdim=True)-mn)/limit).clamp_min(1e-6)
            expected=torch.floor((src-mn)/step+.5)*step.half().float()+mn.half().float()
            # Triton div.full and CUDA division can straddle exact half steps.
            scaled=(src-mn)/step
            tie=(scaled-scaled.floor()-.5).abs()<3e-6
            torch.testing.assert_close(out[~tie],expected[~tie],atol=1e-5,rtol=1e-5)
            assert ((out-expected).abs()<=step.half().float()+1e-5).all()
        a,b=quant(0,0,k.bfloat16(),v.bfloat16(),None)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        print('Kitty pack/unpack pass',h,flush=True)


if __name__=='__main__':
    check(make_kitty())
