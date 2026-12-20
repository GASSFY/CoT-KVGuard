"""HF cache adapter for physically packed pages after K-map calibration.

A correctness bridge: attention receives transient decoded tensors. Persistent
history contains integer pages only; no BF16 shadow history is retained.
"""
from contextvars import ContextVar
from dataclasses import dataclass
import torch
from transformers.cache_utils import Cache, CacheLayerMixin
from .integer_storage import pack_groups

capture_v = ContextVar('capture_v', default=None)


@dataclass
class IntegerPage:
    key: object
    value: object
    heads: int
    inverse: torch.Tensor

    def decode(self):
        h=self.heads
        k=self.key.decode().reshape(h,128,128).transpose(1,2).unsqueeze(0)
        v=self.value.decode().reshape(1,h,128,128)
        v=torch.gather(v,-1,self.inverse.view(1,h,1,128).expand_as(v))
        return k,v

    @property
    def nbytes(self):
        return self.key.nbytes+self.value.nbytes


class FrozenPagePacker:
    """Uses an already calibrated map, and the unchanged V tile selector."""
    def __init__(self, levels, wo_norms):
        from .cot_kvguard import precompute_wo_sorted_blocks
        self.levels=levels
        self.wo=wo_norms
        self.perm,self.inverse,self.weights=precompute_wo_sorted_blocks(wo_norms)

    def __call__(self, layer, k, v):
        from .cot_kvguard import quantize_v_tile32
        if k.shape[0]!=1 or k.shape[-2:]!=(128,128):
            raise ValueError('packed pages require [1,H,128,128]')
        h=k.shape[1]
        lev=torch.as_tensor(self.levels[layer],device=k.device)
        if not bool(((lev>=0)&(lev<=2)).all()):
            raise ValueError('requires calibrated INT2/4/8 map')
        bits=(2<<lev).reshape(h,128,1).expand(h,128,4).reshape(-1)
        pk=pack_groups(k[0].transpose(1,2).reshape(-1,32),bits)
        captured=[]
        token=capture_v.set(captured)
        try:
            quantize_v_tile32(v,self.wo[layer],self.perm[layer],self.inverse[layer],self.weights[layer],
                             vp_mode='write_payload',n_int4_tiles=4)
        finally:
            capture_v.reset(token)
        groups,tile_mask=captured[0]
        vb=torch.where(tile_mask.reshape(h,4,1,4).expand(h,4,32,4),4,2).reshape(-1)
        pv=pack_groups(groups.reshape(-1,32),vb)
        return IntegerPage(pk,pv,h,self.inverse[layer].to(v.device))


class IntegerCacheLayer(CacheLayerMixin):
    is_compileable=False
    is_sliding=False

    def __init__(self,index,packer,sink=32):
        super().__init__()
        self.index,self.packer,self.sink=index,packer,sink
        self.pages=[]
        self.cur_len=0
        self.keys=self.values=None

    def lazy_initialization(self,key_states):
        self.is_initialized=True

    def update(self,key_states,value_states,cache_kwargs=None):
        if key_states.shape[0]!=1:
            raise ValueError('integer cache currently requires batch=1')
        if self.keys is None:
            self.keys=key_states.clone();self.values=value_states.clone()
            self.lazy_initialization(key_states)
        else:
            # Seal previous complete pages before the next attention call.
            while self.keys.shape[2]>=self.sink+128:
                self.pages.append(self.packer(self.index,self.keys[:,:,self.sink:self.sink+128],self.values[:,:,self.sink:self.sink+128]))
                self.keys=torch.cat((self.keys[:,:,:self.sink],self.keys[:,:,self.sink+128:]),2)
                self.values=torch.cat((self.values[:,:,:self.sink],self.values[:,:,self.sink+128:]),2)
            self.keys=torch.cat((self.keys,key_states),2)
            self.values=torch.cat((self.values,value_states),2)
        self.cur_len+=key_states.shape[2]
        # These tensors are consumed by attention and are not retained by cache.
        decoded=[p.decode() for p in self.pages]
        return (torch.cat([self.keys[:,:,:self.sink]]+[p[0] for p in decoded]+[self.keys[:,:,self.sink:]],2),
                torch.cat([self.values[:,:,:self.sink]]+[p[1] for p in decoded]+[self.values[:,:,self.sink:]],2))

    def get_seq_length(self):return self.cur_len
    def get_max_cache_shape(self):return -1
    def get_mask_sizes(self,cache_position):return self.cur_len+cache_position.shape[0],0

    @property
    def nbytes(self):
        raw=0 if self.keys is None else sum(x.numel()*x.element_size() for x in (self.keys,self.values))
        return raw+sum(p.nbytes for p in self.pages)


class IntegerInferenceCache(Cache):
    def __init__(self,num_layers,packer,sink=32):
        super().__init__(layers=[IntegerCacheLayer(i,packer,sink) for i in range(num_layers)])

    @property
    def nbytes(self):return sum(layer.nbytes for layer in self.layers)
