"""Affine quantization with IEEE division and ties-to-even rounding."""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _last(X,Y, GROUPS:tl.constexpr, GS:tl.constexpr, QMAX:tl.constexpr):
    r = tl.program_id(0)*32 + tl.arange(0,32)
    c = tl.arange(0,GS)
    x = tl.load(X+r[:,None]*GS+c[None,:],r[:,None]<GROUPS,0).to(tl.float32)
    mn = tl.min(x,1)
    sc = tl.maximum((tl.max(x,1)-mn)*(1.0/QMAX),1.e-6)
    code = libdevice.nearbyint(tl.div_rn(x-mn[:,None],sc[:,None]))
    y = libdevice.add_rn(libdevice.mul_rn(tl.minimum(tl.maximum(code,0),QMAX),sc[:,None]),mn[:,None])
    tl.store(Y+r[:,None]*GS+c[None,:],y,r[:,None]<GROUPS)


@tr.jit
def _key(X,Y,LV,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,SB:tl.constexpr,SH:tl.constexpr,ST:tl.constexpr,SD:tl.constexpr):
    bh, tg, cg = tl.program_id(0),tl.program_id(1),tl.program_id(2)
    t = tg*32+tl.arange(0,32)
    d = cg*32+tl.arange(0,32)
    x = tl.load(X+(bh//H)*SB+(bh%H)*SH+t[:,None]*ST+d[None,:]*SD).to(tl.float32)
    lev = tl.load(LV+(bh%H)*D+d)
    qmax = tl.where(lev==0,3.,tl.where(lev==1,15.,255.))
    mn = tl.min(x,0)
    sc = tl.maximum((tl.max(x,0)-mn)*tl.where(lev==0,1.0/3,tl.where(lev==1,1.0/15,1.0/255)),1.e-6)
    code = libdevice.nearbyint(tl.div_rn(x-mn[None,:],sc[None,:]))
    y = libdevice.add_rn(libdevice.mul_rn(tl.minimum(tl.maximum(code,0),qmax[None,:]),sc[None,:]),mn[None,:])
    y = tl.where(lev[None,:]==3,x,y)
    tl.store(Y+bh*T*D+t[:,None]*D+d[None,:],y)


def last_dim(x,bits,group_size):
    src=x.contiguous()
    out=torch.empty_like(src)
    groups=x.numel()//group_size
    _last[(tr.cdiv(groups,32),)](src,out,groups,group_size,float((1<<bits)-1),enable_fp_fusion=False)
    return out


_level_cache={}


def key_by_level(x,levels):
    # Content key avoids stale masks when numpy allocations reuse addresses.
    key=(levels.tobytes(),str(x.device))
    lv=_level_cache.get(key)
    if lv is None:
        if len(_level_cache)>4096:
            _level_cache.clear()
        lv=torch.as_tensor(levels.copy(),device=x.device,dtype=torch.uint8)
        _level_cache[key]=lv
    b,h,t,d=x.shape
    out=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    _key[(b*h,t//32,d//32)](x,out,lv,h,t,d,*x.stride(),num_warps=4,enable_fp_fusion=False)
    return out


@tr.jit
def _value(X,Y,PERM,MASK,H:tl.constexpr,SH:tl.constexpr,ST:tl.constexpr):
    r=tl.program_id(0)*32+tl.arange(0,32)
    c=tl.arange(0,32)
    h=r//512
    t=(r%512)//4
    g=r%4
    d=tl.load(PERM+h[:,None]*128+g[:,None]*32+c[None,:],h[:,None]<H,0)
    x=tl.load(X+h[:,None]*SH+t[:,None]*ST+d,h[:,None]<H,0).to(tl.float32)
    high=tl.load(MASK+h*16+(t//32)*4+g,h<H,0)
    qmax=tl.where(high,15.,3.)
    mn=tl.min(x,1)
    sc=tl.maximum((tl.max(x,1)-mn)*tl.where(high,1./15,1./3),1e-6)
    code=libdevice.nearbyint(tl.div_rn(x-mn[:,None],sc[:,None]))
    y=libdevice.add_rn(libdevice.mul_rn(tl.minimum(tl.maximum(code,0),qmax[:,None]),sc[:,None]),mn[:,None])
    tl.store(Y+h[:,None]*16384+t[:,None]*128+d,y,h[:,None]<H)


def value_selected(x,perm,mask):
    out=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    h=x.shape[1]
    _value[(tr.cdiv(h*512,32),)](x,out,perm,mask,h,x.stride(1),x.stride(2),enable_fp_fusion=False)
    return out
