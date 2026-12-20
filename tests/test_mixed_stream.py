import torch
from cot_kvguard.kernels.mixed_stream import MixedStream
from cot_kvguard.cot_kvguard import quantize_k_by_level_map,quantize_v_tile32,precompute_wo_sorted_blocks

def test_stream(chunk=1):
    torch.manual_seed(2026)
    n,h=2,8
    levels=torch.randint(0,3,(n,h,128)).numpy()
    norms=torch.rand(n,h,128)
    perm,inv,wt=precompute_wo_sorted_blocks(norms)
    s=MixedStream(levels,norms,4,chunk=chunk)
    rand=lambda *a:torch.randn(a,device='cuda',dtype=torch.bfloat16)
    s.k.normal_()
    s.v.normal_()
    keys=[s.k[:,:,:32]]
    values=[s.v[:,:,:32]]
    for page in range(3):
        k,v=rand(n,h,128,128),rand(n,h,128,128)
        s.seal(page,k,v)
        keys.append(torch.cat([quantize_k_by_level_map(k[i:i+1],levels[i],32) for i in range(n)]))
        values.append(torch.cat([quantize_v_tile32(v[i:i+1],norms[i],perm[i],inv[i],wt[i],vp_mode='write_payload',n_int4_tiles=4) for i in range(n)]))
        for tail in [1,31,32,127,128]:
            for i in range(n):
                q=rand(1,h*4,1,128)
                a=s.attention(i,q,torch.tensor(32+128*(page+1)+tail,device='cuda',dtype=torch.int32))
                x,y=[torch.cat(xs+[b[:,:,32:32+tail]],2)[i:i+1] for xs,b in [(keys,s.k),(values,s.v)]]
                ref=torch.nn.functional.scaled_dot_product_attention(q,x,y,enable_gqa=True)
                torch.testing.assert_close(a,ref,atol=.005,rtol=.01)
    print('30 checks passed')
if __name__=="__main__":
    for c in (1,2,4): test_stream(c)
