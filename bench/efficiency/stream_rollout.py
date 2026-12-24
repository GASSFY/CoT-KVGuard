"""Batch-one full-model, greedy, fixed-length serving benchmark.
Use refresh for page-calibrated all-sealed 2.48-bit. Mixed retains the old prompt-only control.
Graph capture is warmed separately. Includes prompt processing, packing,
position updates, new page seals, sampling and synchronized wall time.
"""
import argparse
import hashlib
import gc
import json
import statistics
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from cot_kvguard.cot_kvguard import build_k_level_map
from cot_kvguard.kernels.mixed_stream import MixedStream
from cot_kvguard.kernels.split_decode import split_decode
from cot_kvguard.offline_prior import load_prior_artifact
from cot_kvguard.presets import SEALED_PRIOR, LONG_RANGE_CONTROL, load_sealed_prior, sealed_248
from cot_kvguard.probe_runner import compute_wo_channel_norms
from eval.aime_round1 import save


from .refresh_stream import RefreshCache


class Runner:
    def __init__(self,model,norms,prior,mode,prompt,decode,chunk,alpha=1.):
        self.chunk=chunk
        self.mode=mode
        self.model=model
        self.h=model.config.num_key_value_heads
        self.n=len(model.model.layers)
        self.norms=norms
        self.prior=prior
        self.prompt=prompt
        self.decode=decode
        self.graph=None
        self.pos=torch.zeros(1,dtype=torch.long,device='cuda')
        self.token=torch.zeros(1,1,dtype=torch.long,device='cuda')
        self.start=prompt.size(1)
        assert (self.start-32)%128==0 and self.start>=160
        self.capacity=self.start+decode
        self.refresh = None
        self.staging = False
        if mode == 'refresh':
            self.refresh = RefreshCache(norms, prior, self.start, self.capacity, alpha, chunk)
            self.stream = self.refresh.s
        if mode.startswith('bf16'):
            self.k=torch.zeros(self.n,self.h,self.capacity,128,dtype=torch.bfloat16,device='cuda')
            self.v=torch.zeros_like(self.k)

    def attend(self,module,query,key,value,attention_mask,**kwargs):
        i=module.layer_idx
        if query.shape[2]>1:
            if self.mode.startswith('bf16'):
                self.k[i,:,:self.start].copy_(key[0])
                self.v[i,:,:self.start].copy_(value[0])
            elif self.refresh:
                self.refresh.prefill(i,query,key[0],value[0])
            else:
                self.prefill.append((key[0],value[0]))
                self.q0.append(query[0].float().abs().reshape(self.h,-1,128).mean(1))
                kk=key[0,:,32:].reshape(self.h,-1,128,128)
                self.kr.append((kk.amax(2).float()-kk.amin(2).float()).mean(1))
            out=torch.nn.functional.scaled_dot_product_attention(query,key,value,is_causal=True,enable_gqa=True)
        elif self.mode.startswith('bf16'):
            self.k[i].index_copy_(1,self.pos,key[0])
            self.v[i].index_copy_(1,self.pos,value[0])
            out=split_decode(query,self.k[i:i+1],self.v[i:i+1],valid_length=self.length,split_size=128 if self.mode=='bf16_128' else 64)
        else:
            self.stream.k[i].index_copy_(1,self.tail,key[0])
            self.stream.v[i].index_copy_(1,self.tail,value[0])
            if self.staging:
                out=self.stream.attention(i,query,self.length,self.refresh.ptr,self.refresh.boundary)
            else:
                out=self.stream.attention(i,query,self.length)
        return out.transpose(1,2).contiguous(),None

    def init(self):
        self.prefill,self.q0,self.kr=[],[],[]
        if self.refresh:
            self.refresh.begin()
        out=self.model(input_ids=self.prompt,use_cache=False,logits_to_keep=1)
        self.token.copy_(out.logits[:,-1].argmax(-1,keepdim=True))
        self.pos.fill_(self.start)
        if self.refresh:
            self.cache_bytes=self.refresh.nbytes()
            return
        if self.mode.startswith('bf16'):
            self.cache_bytes=self.k.nbytes+self.v.nbytes
            return
        levels=build_k_level_map(torch.stack(self.q0),torch.stack(self.kr),kh_mode='offline_prior',
                                 offline_head_prior=self.prior,target_k_bits=2.453125)
        if not hasattr(self,'stream'):
            self.levels=levels
            self.stream=MixedStream(levels,self.norms,(self.capacity-32)//128,chunk=self.chunk)
        elif not (levels==self.levels).all():
            raise ValueError('graph benchmark requires same calibrated prompt')
        s=self.stream
        for i,(k,v) in enumerate(self.prefill):
            s.k[i,:,:32].copy_(k[:,:32])
            s.v[i,:,:32].copy_(v[:,:32])
        for page in range((self.start-32)//128):
            t=32+128*page
            s.seal(page,*[torch.stack([uv[j][:,t:t+128] for uv in self.prefill]) for j in range(2)])
        self.prefill.clear()
        self.cache_bytes=s.nbytes()

    def step(self):
        self.length=(self.pos+1).int()
        self.tail=32+(self.pos-32)%128
        y=self.model(input_ids=self.token,position_ids=self.pos.view(1,1),cache_position=self.pos,
                     use_cache=False,logits_to_keep=1)
        self.token.copy_(y.logits[:,-1].argmax(-1,keepdim=True))
        self.pos.add_(1)

    def capture(self,position):
        for _ in range(2):
            self.step()
            self.pos.fill_(position)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.step()
        return graph

    def warm(self):
        self.init()
        if self.refresh:
            self.staging=True
            self.first=self.capture(self.start)
            self.init()
            for end in range(self.start+1,min(self.capacity,self.refresh.boundary)+1):
                self.first.replay()
                if (end-32)%128==0:
                    self.refresh.seal(end)
            self.staging=False
            if self.capacity>self.refresh.boundary:
                self.graph=self.capture(self.refresh.boundary)
            if self.capacity>=self.refresh.boundary:
                self.refresh.captured=True
            else:
                del self.refresh.keys,self.refresh.q
            torch.cuda.synchronize()
            return
        for _ in range(2):
            self.step()
            self.pos.fill_(self.start)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.step()
        self.init()
        self.graph.replay()
        torch.cuda.synchronize()
        assert self.pos.item()==self.start+1

    def measure(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        self.init()
        torch.cuda.synchronize()
        mid=time.perf_counter()
        for step in range(self.decode):
            if self.refresh:
                end_pos=self.start+step+1
                (self.first if end_pos<=self.refresh.boundary else self.graph).replay()
                if (end_pos-32)%128==0:
                    self.refresh.seal(end_pos)
                continue
            self.graph.replay()
            if not self.mode.startswith('bf16') and (step+1)%128==0:
                s=self.stream
                s.seal((self.start-32+step)//128,s.k[:,:,32:],s.v[:,:,32:])
        torch.cuda.synchronize()
        end=time.perf_counter()
        assert self.pos.item()==self.capacity
        staging=0
        if self.refresh:
            self.cache_bytes=self.refresh.nbytes()
            staging=self.refresh.staging_bytes
            if self.capacity<self.refresh.boundary:
                self.cache_bytes+=staging
                del self.refresh.keys,self.refresh.q
        return dict(request_ms=(end-start)*1000,staging_mib=staging/2**20,prefill_ms=(mid-start)*1000,decode_tps=self.decode/(end-mid),
                    request_tps=(self.decode+1)/(end-start),cache_mib=self.cache_bytes/2**20,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,last_token=self.token.item())


@torch.inference_mode()
def main(args):
    name="deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    if args.smoke:
        model.model.layers=model.model.layers[:2]
        model.config.num_hidden_layers=2
    model.cuda().eval()
    norms=compute_wo_channel_norms(model)
    prior=load_sealed_prior()
    control=load_prior_artifact(LONG_RANGE_CONTROL)[0] if 'long_range' in args.modes else None
    cfg=sealed_248()
    digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    source=json.loads(Path("results/aime60_round1/bf16/aime2025_1.json").read_text())['completion']
    tokens=tok(source,add_special_tokens=False).input_ids
    report=dict(policy=cfg.name,prior_sha256=digest(SEALED_PRIOR),
                control_sha256=digest(LONG_RANGE_CONTROL) if control is not None else None,
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                k_bits=cfg.k_target_bits,v_bits=2+0.125*cfg.v_int4_tiles,
                chunk=args.chunk,model=name,layers=len(model.model.layers),gpu=torch.cuda.get_device_name(),
                decode_steps=args.decode,calibration={'refresh':'tcal_refresh_512','mixed':'prompt_only'},alpha=args.alpha,mode='greedy fixed length, warm graph',rows=[])
    for length in args.context:
        prompt=torch.tensor([(tokens*(length//len(tokens)+2))[:length+32]],device='cuda')
        for mode in args.modes:
            use_control=mode=='long_range'
            weights=control if use_control else prior
            runner=Runner(model,norms,weights[:len(model.model.layers)],'refresh' if use_control else mode,
                          prompt,args.decode,args.chunk,args.alpha)
            ALL_ATTENTION_FUNCTIONS['stream_bench']=runner.attend
            model.config._attn_implementation='stream_bench'
            runner.warm()
            rows=[runner.measure() for _ in range(args.repeats)]
            item=dict(context=length+32,mode=mode,samples=rows,
                      medians={k:statistics.median(r[k] for r in rows) for k in rows[0] if k!='last_token'})
            assert len(set(r['last_token'] for r in rows))==1
            print(item['context'],mode,item['medians'],flush=True)
            if runner.refresh and hasattr(runner.refresh,'levels'):
                bits=2 << runner.refresh.levels
                assert bits.mean()==cfg.k_target_bits
                item.update(prior_kind='long_range' if use_control else 'all_sealed',
                            max_layer_bits=int(bits.sum((1,2)).max()),measured_k_bits=float(bits.mean()))
            report['rows'].append(item)
            save(Path(args.output),report)
            ALL_ATTENTION_FUNCTIONS['stream_bench']=None
            del runner
            gc.collect()
            torch.cuda.empty_cache()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--modes",nargs="+",choices=["bf16","bf16_128","mixed","refresh","long_range"],default=["bf16","bf16_128","refresh"])
    parser.add_argument("--alpha",type=float,choices=(0.,0.5,1.),default=1.)
    parser.add_argument("--chunk",type=int,default=4,choices=(1,2,4))
    parser.add_argument('--context',type=int,nargs='+',default=[2048,8192,16384,32768])
    parser.add_argument('--decode',type=int,default=256)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',default='results/system/sealed_248/stream.json')
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
