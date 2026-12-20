"""Run the CUDA packed attention backend on real model projections.

This gate does not change generation. It checks that the native backend agrees
with its PyTorch packed reference on activations produced by the target model.
"""
from __future__ import annotations
import argparse, json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cot_kvguard.packed_cache import pack_page, packed_sdpa


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--output', default='results/kernel_model_gate.json'); a=ap.parse_args()
    model_id='deepseek-ai/DeepSeek-R1-Distill-Llama-8B'
    tok=AutoTokenizer.from_pretrained(model_id)
    model=AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).cuda().eval()
    ids=tok('Solve this short reasoning problem carefully.', return_tensors='pt').input_ids.cuda()
    ids=ids[:, :a.tokens]
    with torch.no_grad():
        h=model.model.embed_tokens(ids)
        attn=model.model.layers[0].self_attn
        q=attn.q_proj(h).view(1,-1,model.config.num_attention_heads,model.config.hidden_size//model.config.num_attention_heads).transpose(1,2)
        k=attn.k_proj(h).view(1,-1,model.config.num_key_value_heads,model.config.hidden_size//model.config.num_attention_heads).transpose(1,2)
        v=attn.v_proj(h).view_as(k)
        q=q[:,:,-1:,:]
        kp,vp=pack_page(k,2),pack_page(v,2)
        ref=packed_sdpa(q,kp,vp).squeeze(-2)
        from cot_kvguard.kernels.cuda_backend import cuda_decode
        got=cuda_decode(q,kp,vp)
        err=(got.float()-ref.float()).abs()
    result={'tokens':int(ids.shape[1]),'layer':0,'max_abs':float(err.max()),'mean_abs':float(err.mean()),'pass':bool(err.max()<=1e-2)}
    print(json.dumps(result,indent=2)); json.dump(result,open(a.output,'w'),indent=2)
    if not result['pass']: raise SystemExit('kernel model gate failed')
if __name__=='__main__': main()
