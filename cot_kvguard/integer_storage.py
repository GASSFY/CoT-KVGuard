"""Compact affine groups: integer payload with explicit FP32 metadata.

Input groups are original (not already fake-quantized) FP32/BF16 values.
The caller owns K time grouping and V channel permutation/tile selection.
"""
from dataclasses import dataclass
import torch
from .quant_ops import pack_affine_last_dim, unpack_affine_last_dim


@dataclass
class IntegerGroups:
    indices: tuple
    payloads: tuple
    minimum: tuple
    scale: tuple
    shape: tuple
    dtype: torch.dtype

    @property
    def nbytes(self):
        return sum(t.numel()*t.element_size() for group in
                   (self.indices,self.payloads,self.minimum,self.scale) for t in group)

    def decode(self):
        out=torch.empty(self.shape,device=self.payloads[0].device,dtype=self.dtype)
        for bits,idx,c,m,s in zip((2,4,8),self.indices,self.payloads,self.minimum,self.scale):
            if idx.numel():
                out[idx.long()]=unpack_affine_last_dim(c,m,s,(idx.numel(),32),bits,32,self.dtype)
        return out


def pack_groups(groups,bits):
    if groups.ndim!=2 or groups.shape[1]!=32 or bits.shape!=(groups.shape[0],):
        raise ValueError('Expected groups [N,32] and bits [N]')
    if not bool(((bits==2)|(bits==4)|(bits==8)).all()):
        raise ValueError('Only INT2/INT4/INT8 groups are supported')
    indices=[];payloads=[];minimum=[];scale=[]
    for bit in (2,4,8):
        idx=(bits==bit).nonzero().flatten()
        if idx.numel():
            c,m,s,_=pack_affine_last_dim(groups[idx],bit,32)
        else:
            c=torch.empty((0,1,4*bit),device=groups.device,dtype=torch.uint8)
            m=torch.empty((0,1),device=groups.device,dtype=torch.float32)
            s=torch.empty_like(m)
        indices.append(idx.to(torch.int32));payloads.append(c);minimum.append(m);scale.append(s)
    return IntegerGroups(tuple(indices),tuple(payloads),tuple(minimum),tuple(scale),tuple(groups.shape),groups.dtype)
