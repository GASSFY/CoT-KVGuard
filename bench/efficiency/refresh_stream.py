"""Two-stage packed cache with all-sealed 2.48-bit's page-aligned calibration boundary."""
import numpy as np
import torch
from cot_kvguard.kernels.mixed_stream import MixedStream
from .policy_bridge import calibration_pages, levels_from_cache, prompt_abs_q


class RefreshCache:
    def __init__(self, norms, prior, start, capacity, alpha, chunk):
        self.n, self.h, _ = norms.shape
        self.start = start
        self.prior = prior
        self.alpha = alpha
        self.boundary = 32 + 128 * calibration_pages(start)
        assert 32 <= start < self.boundary
        # Only the V layout is used until refresh. Allocate K codes at refresh.
        self.s = MixedStream(np.zeros((self.n,self.h,128),dtype=np.int32),
                             norms,(capacity-32)//128,chunk)
        self.s.kc = self.s.kc.new_empty((self.n, self.s.pages, 1))
        self.ptr = torch.zeros(1, dtype=torch.long, device='cuda')
        self.captured = False

    def begin(self):
        self.keys = torch.empty((self.n,self.h,self.boundary,128),device='cuda',dtype=torch.bfloat16)
        # The graph reads this address on device. All writes/reads stay on one stream.
        self.ptr.fill_(self.keys.data_ptr())
        self.q = torch.empty_like(self.keys[:,:,0],dtype=torch.float32)
        self.staging_bytes = self.keys.nbytes + self.q.nbytes

    def prefill(self,i,q,k,v):
        s = self.s
        self.q[i].copy_(prompt_abs_q(q,self.h))
        self.keys[i,:,:self.start].copy_(k)
        tail = (self.start-32)%128
        for dst,src in [(s.k,k),(s.v,v)]:
            dst[i,:,:32].copy_(src[:,:32])
            if tail:
                dst[i,:,32:32+tail].copy_(src[:,-tail:])
        s.seal_prefill_layer(i,None,v)

    def seal(self,end):
        assert (end-32)%128==0
        s = self.s
        page = (end-32)//128-1
        if end <= self.boundary:
            self.keys[:,:,end-128:end].copy_(s.k[:,:,32:])
            s.seal(page,None,s.v[:,:,32:])
            if end == self.boundary:
                self.refresh()
        else:
            s.seal(page,s.k[:,:,32:],s.v[:,:,32:])

    def refresh(self):
        s = self.s
        levels = levels_from_cache(self.q,self.keys,self.prior,self.alpha)
        if self.captured and not np.array_equal(levels,self.levels):
            raise RuntimeError("Fixed-input level map changed on graph replay")
        self.levels = levels
        bits = 2 << torch.as_tensor(levels,dtype=torch.int32,device='cuda')
        s.kb.view(self.n,self.h,4,128).copy_(bits[:,:,None,:])
        s.ko.copy_(s.kb.cumsum(1,dtype=torch.int32)-s.kb)
        if not self.captured:
            width = int(s.kb.sum(1).max())
            s.kc = s.kc.new_empty((self.n,s.pages,width))
        for i in range(self.n):
            s.seal_keys_layer(i,self.keys[i])
        self.ptr.zero_()
        del self.keys,self.q

    def nbytes(self):
        return self.s.nbytes()+self.ptr.nbytes
