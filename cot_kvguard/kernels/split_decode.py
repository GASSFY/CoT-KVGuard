"""Parallel split-token decode. No token-serial CTA or expanded packed KV cache."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _partial(Q, K, V, KM, KS, VM, VS, P, L, T,
             HQ: tl.constexpr, HK: tl.constexpr, QB: tl.constexpr, QH: tl.constexpr,
             KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr,
             VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr,
             N: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr, BITS: tl.constexpr, T_PTR: tl.constexpr):
    if T_PTR:
        T = tl.load(T)
    head, part = tl.program_id(0), tl.program_id(1)
    b, h = head // HQ, head % HQ
    hk = h // (HQ // HK)
    t = part * S + tl.arange(0, S)
    d = tl.arange(0, 128)
    q = tl.load(Q + b * QB + h * QH + d).to(tl.float32)
    if BITS:
        row = (b * HK + hk) * T + t[:, None]
        off = row * (128 * BITS // 8) + d[None, :] // (8 // BITS)
        meta = row * 4 + d[None, :] // 32
        kc = tl.load(K + off, t[:, None] < T, 0)
        vc = tl.load(V + off, t[:, None] < T, 0)
        shift = (d[None, :] % (8 // BITS)) * BITS
        k = ((kc >> shift) & ((1 << BITS) - 1)).to(tl.float32)
        v = ((vc >> shift) & ((1 << BITS) - 1)).to(tl.float32)
        k = (k * tl.load(KS + meta, t[:, None] < T, 0) + tl.load(KM + meta, t[:, None] < T, 0)).to(Q.dtype.element_ty).to(tl.float32)
        v = (v * tl.load(VS + meta, t[:, None] < T, 0) + tl.load(VM + meta, t[:, None] < T, 0)).to(Q.dtype.element_ty).to(tl.float32)
    else:
        k = tl.load(K + b * KB + hk * KH + t[:, None] * KT + d[None, :], t[:, None] < T, 0).to(tl.float32)
        v = tl.load(V + b * VB + hk * VH + t[:, None] * VT + d[None, :], t[:, None] < T, 0).to(tl.float32)
    scores = tl.sum(k * q[None, :], 1) * SCALE
    scores = tl.where(t < T, scores, -float('inf'))
    m = tl.maximum(tl.max(scores, 0), -1.0e30)
    w = tl.exp(scores - m)
    denom = tl.maximum(tl.sum(w, 0), 1.0e-30)
    val = tl.sum(v * w[:, None], 0) / denom
    tl.store(P + (head * N + part) * 128 + d, val)
    tl.store(L + head * N + part, m + tl.log(denom))


@tr.jit
def _merge(P, L, O, N: tl.constexpr, R: tl.constexpr):
    head = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, 128)
    l = tl.load(L + head * N + r, r < N, -float('inf'))
    w = tl.exp(l - tl.max(l, 0))
    p = tl.load(P + (head * N + r[:, None]) * 128 + d[None, :], r[:, None] < N, 0)
    out = tl.sum(p * w[:, None], 0) / tl.sum(w, 0)
    tl.store(O + head * 128 + d, out)


def split_decode(q, k, v, *, key_page=None, value_page=None, scale=None, split_size=64, tensor_cores=True, valid_length=None):
    if not q.is_cuda or q.ndim != 4:
        raise ValueError('split_decode requires a CUDA query of rank four')
    b, h, _, d = q.shape
    if d != 128 or q.shape[2] != 1 or q.stride(-1) != 1:
        raise ValueError('split_decode requires [B,H,1,128] with contiguous channels')
    if key_page is None:
        if (k.ndim != 4 or k.shape != v.shape or k.shape[0] != b or k.shape[-1] != d
                or k.device != q.device or v.device != q.device
                or k.dtype != q.dtype or v.dtype != q.dtype
                or k.stride(-1) != 1 or v.stride(-1) != 1):
            raise ValueError('KV must share query device/dtype/batch and have contiguous channels')
        hk, t = k.shape[1:3]
        bits = 0
        km = ks = vm = vs = q
        strides = (*k.stride()[:3], *v.stride()[:3])
    else:
        hk, t = key_page.shape[1:3]
        bits = key_page.bits
        k, km, ks = key_page.codes, key_page.minimum, key_page.scale
        v, vm, vs = value_page.codes, value_page.minimum, value_page.scale
        strides = (0,) * 6
    if t < 1 or h % hk:
        raise ValueError('nonempty KV and divisible GQA heads required')
    n = tr.cdiv(t, split_size)
    p = torch.empty((b*h, n, 128), device=q.device, dtype=torch.float32)
    l = torch.empty((b*h, n), device=q.device, dtype=torch.float32)
    out = torch.empty((b,h,1,128), device=q.device, dtype=q.dtype)
    use_tc = tensor_cores and h // hk <= 16 and q.dtype in (torch.float16, torch.bfloat16)
    kernel = _gqa_partial if use_tc else _partial
    kernel[(b*hk if use_tc else b*h,n)](q,k,v,km,ks,vm,vs,p,l,t if valid_length is None else valid_length,h,hk,q.stride(0),q.stride(1),*strides,n,split_size,
                        128**-0.5 if scale is None else scale,bits,valid_length is not None,num_warps=4,enable_fp_fusion=False)
    _merge[(b*h,)](p,l,out,n,tr.next_power_of_2(n),num_warps=4)
    return out


@tr.jit
def _gqa_partial(Q,K,V,KM,KS,VM,VS,P,L,T,
                 HQ:tl.constexpr,HK:tl.constexpr,QB:tl.constexpr,QH:tl.constexpr,
                 KB:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,
                 VB:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr,
                 N:tl.constexpr,S:tl.constexpr,SCALE:tl.constexpr,BITS:tl.constexpr,T_PTR:tl.constexpr):
    if T_PTR:
        T=tl.load(T)
    bh,part=tl.program_id(0),tl.program_id(1)
    b,hk=bh//HK,bh%HK
    r=tl.arange(0,16)
    h=hk*(HQ//HK)+r
    t=part*S+tl.arange(0,S)
    d=tl.arange(0,128)
    q=tl.load(Q+b*QB+h[:,None]*QH+d[None,:],r[:,None]<(HQ//HK),0)
    if BITS:
        row=bh*T+t[:,None]
        off=row*(128*BITS//8)+d[None,:]//(8//BITS)
        meta=row*4+d[None,:]//32
        shift=(d[None,:]%(8//BITS))*BITS
        kc=tl.load(K+off,t[:,None]<T,0)
        vc=tl.load(V+off,t[:,None]<T,0)
        k=(((kc>>shift)&((1<<BITS)-1)).to(tl.float32)*tl.load(KS+meta,t[:,None]<T,0)+tl.load(KM+meta,t[:,None]<T,0)).to(q.dtype)
        v=(((vc>>shift)&((1<<BITS)-1)).to(tl.float32)*tl.load(VS+meta,t[:,None]<T,0)+tl.load(VM+meta,t[:,None]<T,0)).to(q.dtype)
    else:
        k=tl.load(K+b*KB+hk*KH+t[:,None]*KT+d[None,:],t[:,None]<T,0)
        v=tl.load(V+b*VB+hk*VH+t[:,None]*VT+d[None,:],t[:,None]<T,0)
    scores=tl.dot(q,tl.trans(k))*SCALE
    scores=tl.where(t[None,:]<T,scores,-float('inf'))
    m=tl.maximum(tl.max(scores,1),-1.0e30)
    w=tl.exp(scores-m[:,None])
    denom=tl.maximum(tl.sum(w,1),1.0e-30)
    val=tl.dot(w.to(q.dtype),v)/denom[:,None]
    head=b*HQ+h
    tl.store(P+(head[:,None]*N+part)*128+d[None,:],val,r[:,None]<(HQ//HK))
    tl.store(L+head*N+part,m+tl.log(denom),r<(HQ//HK))
