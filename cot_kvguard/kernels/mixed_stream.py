"""Single-request 128d mixed K/V cache. Each affine group lives in 2,4 or 8
32-bit words. Decode consumes packed groups in registers, including an unsealed
BF16 tail and the sink, without a full history scratch buffer."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _restore(P,L,O,Order,G:tl.constexpr,N:tl.constexpr,R:tl.constexpr):
    head=tl.program_id(0)
    d=tl.arange(0,128)
    r=tl.arange(0,R)
    l=tl.load(L+head*N+r,r<N,-float('inf'))
    w=tl.exp(l-tl.max(l,0))
    val=tl.load(P+(head*N+r[:,None])*128+d[None,:],r[:,None]<N,0)
    vi=tl.load(Order+head//G*128+d)
    tl.store(O+head*128+vi,tl.sum(val*w[:,None],0)/tl.sum(w,0))

from ..cot_kvguard import precompute_wo_sorted_blocks


@triton.jit
def _pack(X, Bits, Off, Code, Meta):
    g = tl.program_id(0)*16 + tl.arange(0,16)
    i = tl.arange(0,32)
    b = tl.load(Bits+g)
    start = tl.load(Off+g)
    x = tl.load(X+g[:,None]*32+i[None,:]).to(tl.float32)
    lo = tl.min(x,1)
    mx = (1<<b)-1
    s = tl.maximum((tl.max(x,1)-lo)*tl.where(b==2,1./3,tl.where(b==4,1./15,1./255)),1.e-6)
    u = libdevice.nearbyint(tl.div_rn(x-lo[:,None],s[:,None]))
    u = tl.minimum(tl.maximum(u,0.),mx[:,None].to(tl.float32)).to(tl.uint32)
    # 32 codes split across b interleaved words
    shifted = u << ((i[None,:] >> tl.where(b==2,1,tl.where(b==4,2,3))[:,None])*b[:,None]).to(tl.uint32)
    v = tl.sum(tl.reshape(shifted,(16,4,8)),1).to(tl.uint32)
    j = tl.arange(0,8)
    tl.store(Code+start[:,None]+j[None,:],v,b[:,None]==8)
    v4 = tl.sum(tl.reshape(v,(16,2,4)),1).to(tl.uint32)
    tl.store(Code+start[:,None]+tl.arange(0,4)[None,:],v4,b[:,None]==4)
    v2 = tl.sum(tl.reshape(v4,(16,2,2)),1).to(tl.uint32)
    tl.store(Code+start[:,None]+tl.arange(0,2)[None,:],v2,b[:,None]==2)
    tl.store(Meta+g*2,lo)
    tl.store(Meta+g*2+1,s)


@triton.jit
def _read(Code,Meta,g,i,b,start):
    word=tl.load(Code+start+(i & (b-1))).to(tl.uint32)
    shift=(i >> tl.where(b==2,1,tl.where(b==4,2,3)))*b
    u=((word>>shift.to(tl.uint32)) & ((1<<b)-1)).to(tl.float32)
    return (u*tl.load(Meta+2*g+1)+tl.load(Meta+2*g)).to(tl.bfloat16)


@triton.jit
def _partial(Q,K,V,KC,VC,KM,VM,KB,KO,VB,VO,Order,Len,P,L,
             H:tl.constexpr,G:tl.constexpr,N:tl.constexpr,QH:tl.constexpr,
             KS:tl.constexpr,VS:tl.constexpr,CHUNK:tl.constexpr,
             DENSE_PTR,DENSE_T:tl.constexpr,LAYER):
    h=tl.program_id(0)
    part=tl.program_id(1)
    length=tl.load(Len)
    pages=(length-33)//128
    r=tl.arange(0,16)
    d=tl.arange(0,128)
    t=tl.arange(0,32)
    head=h*G+r
    dst=head*N+part
    num=pages*(4//CHUNK)
    if part>=num+5:
        tl.store(L+dst,-float('inf'),r<G)
        tl.store(P+dst[:,None]*128+d[None,:],0.,r[:,None]<G)
        return
    q=tl.load(Q+head[:,None]*QH+d[None,:],r[:,None]<G,0)
    if part<num:
        pg=part//(4//CHUNK)
        m=tl.full([16],-1.e30,tl.float32)
        den=tl.full([16],0.,tl.float32)
        acc=tl.full([16,128],0.,tl.float32)
        for split in tl.range(0,CHUNK,num_stages=1):
            gh=(h*4+(part*CHUNK)%4+split)*128
            gk=gh+d
            if DENSE_T:
                dense = tl.load(DENSE_PTR).to(tl.pointer_type(tl.bfloat16))
                pos = 32 + pg*128 + ((part*CHUNK)%4+split)*32 + t
                k = tl.load(dense + ((LAYER*H+h)*DENSE_T+pos[:,None])*128+d[None,:])
            else:
                k=_read(KC+pg*KS,KM+pg*H*1024,gk[None,:],t[:,None],
                        tl.load(KB+gk)[None,:],tl.load(KO+gk)[None,:])
            gv=gh+t[:,None]*4+d[None,:]//32
            gvb=pg*H*512+gv
            v=_read(VC+pg*VS,VM+pg*H*1024,gv,d[None,:]%32,tl.load(VB+gvb),tl.load(VO+gvb))
            z=tl.dot(q,tl.trans(k))*0.08838834764831845
            mx=tl.maximum(m,tl.max(z,1))
            alpha=tl.exp(m-mx)
            w=tl.exp(z-mx[:,None])
            den=den*alpha+tl.sum(w,1)
            acc=acc*alpha[:,None]+tl.dot(w.to(tl.bfloat16),v)
            m=mx
        o=acc/den[:,None]
    else:
        a=(part-num)*32+t
        vi=tl.load(Order+h*128+d)
        k=tl.load(K+h*160*128+a[:,None]*128+d[None,:])
        v=tl.load(V+h*160*128+a[:,None]*128+vi[None,:])
        z=tl.dot(q,tl.trans(k))*0.08838834764831845
        z=tl.where(a[None,:]<length-pages*128,z,-float('inf'))
        m=tl.maximum(tl.max(z,1),-1.e30)
        w=tl.exp(z-m[:,None])
        den=tl.maximum(tl.sum(w,1),1.e-30)
        o=tl.dot(w.to(tl.bfloat16),v)/den[:,None]
    tl.store(P+dst[:,None]*128+d[None,:],o,r[:,None]<G)
    tl.store(L+dst,m+tl.log(den),r<G)


class MixedStream:
    def __init__(self,levels,norms,pages,chunk=1):
        assert chunk in (1,2,4)
        self.chunk=chunk
        self.n,self.h,d=levels.shape
        assert d==128 and levels.min()>=0 and levels.max()<=2 and pages>0
        self.pages=pages
        self.norms=norms.cuda().float()
        self.order,self.inverse,self.weights=precompute_wo_sorted_blocks(norms)
        self.order=self.order.cuda()
        self.inverse=self.inverse.cuda()
        self.weights=self.weights.cuda()
        n,h=self.n,self.h
        self.kb=(2<<torch.as_tensor(levels,device='cuda',dtype=torch.int32))[:,:,None,:].expand(n,h,4,128).contiguous().view(n,-1)
        self.ko=self.kb.cumsum(-1,dtype=torch.int32)-self.kb
        # Dense page storage, padding only to the largest layer.
        ks=int(self.kb.sum(1).max())
        vs=h*1280
        def buf(*shape,dtype=torch.int32):return torch.empty(shape,dtype=dtype,device='cuda')
        self.kc=buf(n,pages,ks)
        self.vc=buf(n,pages,vs)
        self.km=buf(n,pages,h*512,2,dtype=torch.float32)
        self.vm=torch.empty_like(self.km)
        self.vb=buf(n,pages,h*512,dtype=torch.uint8)
        self.vo=buf(n,pages,h*512,dtype=torch.int16)
        self.k=buf(n,h,160,128,dtype=torch.bfloat16).zero_()
        self.v=torch.zeros_like(self.k)
        assert vs<32768

    def nbytes(self):
        return sum(x.nbytes for x in vars(self).values() if torch.is_tensor(x))

    def seal(self,page,k,v):
        n,h=self.n,self.h
        assert 0<=page<self.pages and v.shape==(n,h,128,128) and (k is None or k.shape==v.shape)
        self._seal_batch(k,v,self.order,self.norms,self.weights,self.kb,self.ko,
                         self.kc[:,page],self.vc[:,page],self.km[:,page],self.vm[:,page],
                         self.vb[:,page],self.vo[:,page])

    def seal_prefill(self,prefill,start=32,page=0,count=None,batch_pages=32):
        """Seal full pages from a sequence of per-layer (K,V) pairs. Sink/tail are external."""
        assert len(prefill)==self.n
        for i,(k,v) in enumerate(prefill):
            self.seal_prefill_layer(i,k,v,start,page,count,batch_pages)

    def seal_prefill_layer(self,i,k,v,start=32,page=0,count=None,batch_pages=32):
        """Read [H,T,D] views directly, with bounded page batches and no cross-layer stack."""
        x=k if v is None else v
        assert 0<=i<self.n and x.ndim==3
        assert k is None or v is None or k.shape==v.shape
        assert x.size(0)==self.h and x.size(2)==128 and 0<=start<=x.size(1)
        available=(x.size(1)-start)//128
        if count is None:
            count=available
        assert batch_pages>0 and 0<=count<=available and 0<=page<=self.pages-count
        for base in range(0,count,batch_pages):
            size=min(batch_pages,count-base)
            dest=slice(page+base,page+base+size)
            def pages(x):
                if x is None:
                    return None
                return x.narrow(1,start+128*base,128*size).unflatten(1,(size,128)).transpose(0,1)
            self._seal_batch(pages(k),pages(v),self.order[i:i+1],self.norms[i:i+1],
                             self.weights[i:i+1],self.kb[i].expand(size,-1).contiguous() if k is not None else None,
                             self.ko[i:i+1],self.kc[i,dest],self.vc[i,dest],
                             self.km[i,dest],self.vm[i,dest],self.vb[i,dest],self.vo[i,dest])

    def seal_keys_layer(self,i,k,start=32,page=0,count=None,batch_pages=32):
        """Pack only K after the final calibration map becomes available."""
        self.seal_prefill_layer(i,k,None,start,page,count,batch_pages)

    @staticmethod
    def _seal_batch(k,v,order,norms,weights,kb,ko,kc,vc,km,vm,v_bits,v_offsets):
        # Batch is either all layers of one decode page or many pages of one layer.
        source=k if v is None else v
        n,h=source.shape[:2]
        rows=torch.arange(n,device=source.device,dtype=torch.int32)[:,None]
        def encode(x,b,o,c,m):
            off=o+rows*c.stride(0)
            meta=m if m.is_contiguous() else torch.empty_like(m,memory_format=torch.contiguous_format)
            _pack[(n*h*32,)](x,b,off,c,meta,enable_fp_fusion=False)
            if meta is not m:
                m.copy_(meta)
        if k is not None:
            encode(k.view(n,h,4,32,128).transpose(3,4).contiguous(),kb,ko,kc,km)
        if v is None:
            return
        sorted_v=v.gather(-1,order[:,:,None,:].expand_as(v))
        tiles=sorted_v.view(n,h,4,32,4,32).float()
        spread=tiles.amax((3,5))-tiles.amin((3,5))
        pay=(v.float()*norms[:,:,None,:]).norm(dim=-1).view(n,h,4,32).square().mean(-1).sqrt()
        pay=pay/(pay.mean(-1,keepdim=True)+1.e-8)
        score=pay[...,None]*weights[:,:,None,:]*(.25+.75*spread/(spread.mean((2,3),keepdim=True)+1.e-8))
        ix=score.view(n,h,16).topk(4,-1).indices
        b=torch.full((n,h,16),2,device=v.device,dtype=torch.int32).scatter_(-1,ix,4)
        vb=b.view(n,h,4,1,4).expand(n,h,4,32,4).reshape(n,-1)
        vo=vb.cumsum(-1,dtype=torch.int32)-vb
        v_bits.copy_(vb)
        v_offsets.copy_(vo)
        encode(sorted_v,vb,vo,vc,vm)

    def attention(self,i,q,length,dense_ptr=None,dense_t=0):
        h=self.h
        g=q.shape[1]//h
        assert q.shape==(1,h*g,1,128) and q.dtype==torch.bfloat16 and q.stride(-1)==1 and g<=16
        n=self.pages*(4//self.chunk)+5
        p=torch.empty((h*g,n,128),device=q.device,dtype=torch.float32)
        l=torch.empty((h*g,n),device=q.device,dtype=torch.float32)
        out=torch.empty_like(q,memory_format=torch.contiguous_format)
        _partial[(h,n)](q,self.k[i],self.v[i],self.kc[i],self.vc[i],self.km[i],self.vm[i],
                         self.kb[i],self.ko[i],self.vb[i],self.vo[i],self.order[i],length,p,l,
                         h,g,n,q.stride(1),self.kc.size(-1),self.vc.size(-1),self.chunk,
                         dense_ptr,dense_t,i if dense_t else 0,num_warps=2,enable_fp_fusion=False)
        _restore[(h*g,)](p,l,out,self.order[i],g,n,triton.next_power_of_2(n),num_warps=4)
        return out
