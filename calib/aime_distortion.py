"""Calibrate on the original s1K pair; evaluate K-only interventions on unseen traces."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cot_kvguard.cot_kvguard import build_k_level_map, quantize_k_by_level_map
from cot_kvguard.offline_prior import load_calibration_traces, load_prior_artifact
from cot_kvguard.probe_runner import _rotary_fn_for_model
from eval.aime_round1 import save


def capture(model, ids, prompt_len):
    # Stream one layer at a time so the ongoing rollout can retain its KV cache.
    hidden = model.model.embed_tokens(ids.cpu()).cuda()
    pos = torch.arange(ids.shape[1], device="cuda")[None]
    rope = model.model.rotary_emb.cuda()(hidden, pos)
    rotary = _rotary_fn_for_model(model)
    stats = []
    for layer in model.model.layers:
        layer.cuda()
        att = layer.self_attn
        h = layer.input_layernorm(hidden)
        def proj(fn, n):
            return fn(h).view(1,-1,n,128).transpose(1,2)
        q,k = rotary(proj(att.q_proj,32), proj(att.k_proj,8), *rope)
        v = proj(att.v_proj,8)[0]
        q0 = q[0,:,:prompt_len].float().abs().view(8,4,prompt_len,128).mean((1,2))
        pages = (max(0,prompt_len-32)+512)//128
        early = k[0,:,32:32+128*pages].float().reshape(8,pages,128,128)
        kr = (early.amax(2)-early.amin(2)).mean(1)
        stats.append((q[0,:,1280::16].cpu(), k[0].cpu(), v.cpu(), q0.cpu(), kr.cpu()))
        hidden = layer(hidden, position_ids=pos, position_embeddings=rope, use_cache=False)
        layer.cpu()
    return stats


def measure(row, weight, layouts):
    q,k,v = [x.cuda().float() for x in row[:3]]
    n = k.size(1)
    w = weight.cuda().float()
    t = torch.arange(1280,n,16,device="cuda").view(1,-1,1)
    j = torch.arange(n,device="cuda").view(1,1,-1)
    far = (j>=32) & (t-j>=1024)
    sealed = (j>=32) & (j<32+128*((t-32)//128))
    per_head = []
    deltas = {key: [] for key in layouts}
    baseline = []
    for i in range(8):
        qi = q[4*i:4*i+4]
        ki,vi = k[i],v[i]
        logits = (qi @ ki.T / 128**0.5).masked_fill(j>t,-torch.inf)
        a = logits.softmax(-1)
        o = a @ vi
        baseline.append(o)
        if not layouts:
            # Diagonal approximation across the four query heads sharing each K.
            # ||W(v-o)||^2 via W^T W, without a [query,key,4096] tensor.
            wh = w[:,i*512:(i+1)*512].reshape(-1,4,128).transpose(0,1)
            gram = wh.transpose(1,2) @ wh
            og = o @ gram
            norm = ((vi @ gram)*vi).sum(-1)[:,None,:] + (og*o).sum(-1,keepdim=True) - 2*(og @ vi.T)
            groups = ki.view(-1,32,128)
            ranges2 = (groups.amax(1)-groups.amin(1)).square()
            qscale = (qi.square() @ ranges2.T)/128
            energy = (a.square()*norm.clamp_min(0)*far).view(4,len(qi[0]),-1,32).sum(-1)
            per_head.append((energy*qscale).sum(-1).mean())
        for key, kh in layouts.items():
            approx = qi @ kh[i].T / 128**0.5
            for mask in (far,sealed):
                out = torch.where(mask,approx,logits).softmax(-1) @ vi
                deltas[key].append(out-o)
    if not layouts:
        return torch.stack(per_head).cpu()
    def power(parts):
        x = torch.cat(parts,0).transpose(0,1).reshape(-1,4096)
        return (x @ w.T).square().sum(-1)
    ref = power(baseline).clamp_min(1e-10)
    return torch.stack([(power(parts[i::2])/ref).mean()
                        for parts in deltas.values() for i in range(2)]).cpu()


@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(0.18)
    cfg = json.loads(Path("configs/offline_head_prior.json").read_text())
    mass, meta = load_prior_artifact(cfg["output"])
    traces = load_calibration_traces(dict(cfg["dataset"],seed=0,num_samples=64))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"],torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").eval()
    tests = json.loads(Path("results/aime60_round1/manifest.json").read_text())
    norm = lambda s: "".join(s.lower().split())
    train,held,ids_used = [],[],[]
    for r in traces:
        if any(norm(x["prompt"]) == norm(r["prompt"]) for x in tests):
            continue
        prompt = tok.apply_chat_template([{"role":"user","content":r["prompt"]}],
                                         tokenize=False,add_generation_prompt=True)
        p = tok(prompt,add_special_tokens=False).input_ids
        ids = (p+tok(r["response"],add_special_tokens=False).input_ids)[:8192]
        ids = ids[:len(ids)//32*32]
        if len(ids)<max(2048,len(p)+1024):
            continue
        ids_used.append(r["id"])
        print("trace",r["id"],len(ids),len(p),flush=True)
        stats = capture(model,torch.tensor([ids]),len(p))
        maps = []
        if len(train)==2:
            q0,kr = [torch.stack([s[i] for s in stats]) for i in (3,4)]
            maps = [build_k_level_map(q0,kr,kh_mode="offline_prior",target_k_bits=2.453125,
                                      offline_head_prior=x) for x in (mass,prior)]
        metrics = []
        for i,s in enumerate(stats):
            layouts = {}
            for idx,levels in enumerate(maps):
                kh = s[1].cuda().clone()
                kh[:,32:] = quantize_k_by_level_map(kh[None,:,32:],levels[i],32)[0]
                layouts[idx] = kh.float()
            metrics.append(measure(s,model.model.layers[i].self_attn.o_proj.weight,layouts))
        del stats
        if not maps:
            train.append(torch.stack(metrics))
            if len(train)==2:
                assert ids_used == meta["trace_ids"], (ids_used,meta)
                prior = torch.stack(train).mean(0)
                assert torch.isfinite(prior).all() and prior.min()>=0 and prior.max()>0
                torch.save(dict(head_prior=prior, metadata=dict(trace_ids=ids_used.copy(),
                    model=cfg["model"],stride=16,distance=1024,group_size=32,
                    formula="diagonal GQA projected attention distortion")), "artifacts/dist_e01.pt")
        else:
            vals = torch.stack(metrics).mean(0)
            assert torch.isfinite(vals).all()
            held.append(vals)
            print("mass far/all, dist far/all",vals.tolist(),flush=True)
            if len(held)==6:
                break
    assert len(held)==6
    avg = torch.stack(held).mean(0)
    report = dict(train=ids_used[:2],heldout=ids_used[2:],metrics=["mass_far","mass_all","dist_far","dist_all"],
                  rows=torch.stack(held).tolist(),mean=avg.tolist(),relative_change=(avg[2:]/avg[:2]-1).tolist(),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    save(Path("results/aime60_round3/dist_validation.json"),report)
    print(report)


if __name__=="__main__":
    main()
