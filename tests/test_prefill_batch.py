"""Compare page and layer batch layouts on CPU or real Triton with --cuda."""
import sys
from unittest.mock import patch
import torch
from cot_kvguard.kernels import mixed_stream as ms


class LayoutPack:
    """CPU layout probe. Fill every addressed word, including the final code word."""
    def __getitem__(self, grid):
        def run(x,b,off,c,m,**kwargs):
            assert x.is_contiguous() and b.is_contiguous() and off.is_contiguous()
            assert m.is_contiguous() and grid[0]*16 == b.numel()
            raw=x.float().reshape(-1,32)
            m.view(-1,2).copy_(torch.stack([raw.amin(1),raw.amax(1)],1))
            dst=c.as_strided((c.stride(0)*(len(c)-1)+c.size(1),),(1,))
            for j in range(8):
                mask=b.flatten()>j
                dst[off.flatten()[mask].long()+j]=(raw[mask,j::8].sum(1)*10000).int()
        return run


def check(device):
    torch.manual_seed(171)
    for h in [4,8]:
        n,pages=3,7
        levels=torch.randint(0,3,(n,h,128)).numpy()
        norms=torch.rand(n,h,128)
        def build():
            if device=='cuda':
                return ms.MixedStream(levels,norms,pages)
            # Run the production constructor with CPU factories and no CUDA context.
            empty,as_tensor=torch.empty,torch.as_tensor
            def cpu(fn):
                return lambda *a,**kw: fn(*a,**dict(kw,device='cpu'))
            with patch.object(torch.Tensor,'cuda',lambda x:x),patch.object(torch,'empty',cpu(empty)),patch.object(torch,'as_tensor',cpu(as_tensor)):
                return ms.MixedStream(levels,norms,pages)
        a,b=build(),build()
        names=['kc','vc','km','vm','vb','vo']
        for stream in [a,b]:
            for name in names:
                getattr(stream,name).fill_(17)
        def data():
            return torch.randn(n,32+5*128+11,h,128,device=device,dtype=torch.bfloat16).transpose(1,2)
        k,v=data(),data()
        for pg in range(5):
            i=32+128*pg
            a.seal(pg+1,k[:,:,i:i+128].contiguous(),v[:,:,i:i+128].contiguous())
        b.seal_prefill(list(zip(k,v)),page=1,batch_pages=2)
        for name in names:
            torch.testing.assert_close(getattr(a,name),getattr(b,name),atol=0,rtol=0)
        for name in names:
            getattr(b,name).fill_(17)
        b.seal(1,None,v[:,:,32:160])
        for i in range(n):
            b.seal_prefill_layer(i,None,v[i],start=160,page=2,batch_pages=3)
        for name in names[:1]+['km']:
            assert (getattr(b,name)==17).all()
        for i in range(n):
            b.seal_keys_layer(i,k[i],page=1,batch_pages=3)
        for name in names:
            torch.testing.assert_close(getattr(a,name),getattr(b,name),atol=0,rtol=0)
    print(device,'prefill layout checks passed')


def test_layout():
    with patch.object(ms,'_pack',LayoutPack()):
        check('cpu')


if __name__=='__main__':
    torch.set_num_threads(1)
    test_layout()
    if '--cuda' in sys.argv:
        check('cuda')
