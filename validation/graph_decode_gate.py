"""Graph vs eager teacher-forced logits, cache growth, and in-place page edits."""
from pathlib import Path
import json
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from cot_kvguard.online_paged_quant import PreallocPrefixCache,set_fast_attn_implementation
from cot_kvguard.kernels.graph_decode import GraphDecodeRunner


@torch.inference_mode()
def main():
    torch.manual_seed(5)
    cfg=LlamaConfig(vocab_size=257,hidden_size=512,intermediate_size=1024,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)
    model=LlamaForCausalLM(cfg).to(device='cuda',dtype=torch.bfloat16).eval()
    set_fast_attn_implementation(model)
    def cache():
        return PreallocPrefixCache(n_layers=2,n_kv_heads=2,head_dim=128,batch_size=1,
            init_capacity=128,max_capacity=256,dtype=torch.bfloat16,device=torch.device('cuda'))
    ref_cache,fast_cache=cache(),cache()
    ids=torch.randint(0,257,(1,120),device='cuda')
    for c in (ref_cache,fast_cache):model(input_ids=ids,past_key_values=c,cache_position=torch.arange(120,device='cuda'),use_cache=True)
    runner=None;errors=[];captures=0
    for pos in range(120,145):
        token=torch.randint(0,257,(1,1),device='cuda');position=torch.tensor([pos],device='cuda')
        for c in (ref_cache,fast_cache):c.ensure_capacity(pos+1,slab=128)
        if runner is None or not runner.matches(fast_cache):
            runner=GraphDecodeRunner(model,fast_cache,{})
            captures+=1
        ref=model(input_ids=token,position_ids=position.view(1,1),past_key_values=ref_cache,cache_position=position,use_cache=True).logits[:,-1,:]
        got=runner(token,position,pos)
        error=(ref-got).abs().max().item();assert error<=0.02,(pos,error)
        assert fast_cache.seq_len==ref_cache.seq_len==pos+1
        errors.append(error)
        if pos==130:
            # Graph replay must observe policy edits to old cache pages.
            for c in (ref_cache,fast_cache):
                for layer in c.layers:layer.values[:,:,:64].zero_()
    assert captures==2
    result=dict(pass_gate=True,max_logit_abs=max(errors),captures=captures,steps=len(errors))
    Path('results/graph_decode_gate.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':main()
