"""Exercise physical integer cache through actual Llama attention calls."""
import json
from pathlib import Path
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from cot_kvguard.integer_cache import FrozenPagePacker,IntegerInferenceCache
from cot_kvguard.cot_kvguard import quantize_k_by_level_map,quantize_v_tile32
from cot_kvguard.online_paged_quant import set_fast_attn_implementation

@torch.inference_mode()
def main():
    torch.manual_seed(0)
    levels=np.random.default_rng(0).integers(0,3,(2,2,128))
    wo=torch.rand(2,2,128)
    packer=FrozenPagePacker(levels,wo)
    k=torch.randn(1,2,128,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
    page=packer(0,k,v);gotk,gotv=page.decode()
    refk=quantize_k_by_level_map(k,levels[0])
    refv=quantize_v_tile32(v,wo[0],packer.perm[0],packer.inverse[0],packer.weights[0],vp_mode='write_payload',n_int4_tiles=4)
    assert torch.equal(gotk,refk)
    assert torch.equal(gotv,refv)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=257,hidden_size=512,intermediate_size=1024,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2)).cuda().bfloat16().eval()
    set_fast_attn_implementation(model)
    cache=IntegerInferenceCache(2,packer)
    ids=torch.randint(0,257,(1,288),device='cuda')
    model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
    for pos in range(288,292):
        out=model(input_ids=ids[:,:1],past_key_values=cache,cache_position=torch.tensor([pos],device='cuda'),use_cache=True)
        assert torch.isfinite(out.logits).all()
    raw_bytes=2*2*292*128*2*2
    result=dict(exact_page_roundtrip=True,model_forward=True,pages=[len(x.pages) for x in cache.layers],persistent_bytes=cache.nbytes,bf16_bytes=raw_bytes,ratio=cache.nbytes/raw_bytes)
    assert cache.nbytes<raw_bytes
    Path('results/integer_cache_gate.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':main()
