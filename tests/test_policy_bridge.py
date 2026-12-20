"""Compare packed calibration and V staging with the actual rollout callbacks."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from bench.efficiency.policy_bridge import (
    calibration_pages, levels_from_cache, prompt_abs_q, quantize_values,
)
from cot_kvguard.cot_kvguard import make_online_policy_fns, precompute_wo_sorted_blocks
from cot_kvguard.presets import sweet_271


def check_bridge(device="cpu"):
    torch.manual_seed(173)
    n, h, d = 2, 2, 128
    for prompt, alpha in [(48, False), (159, True), (160, 0.5), (2071, True)]:
        count = calibration_pages(prompt)
        end = 32 + count * 128
        norms = torch.rand(n, h, d)
        prior = torch.rand(n, h)
        blocks = precompute_wo_sorted_blocks(norms)
        q = torch.randn(1, 4*h, prompt, d, dtype=torch.bfloat16, device=device)
        q_ref = sum(part.float().abs().reshape(1,h,4,-1,d).mean(2)[0].sum(1)
                    for part in q.split(1024, dim=2)) / prompt
        q0 = prompt_abs_q(q, h)
        assert torch.equal(q_ref, q0)
        q0 = q0.expand(n, h, d).contiguous()
        k = torch.randn(n, h, end+5, d, dtype=torch.bfloat16, device=device)[:, :, :end]
        v = torch.randn_like(k)
        levels = levels_from_cache(q0, k, prior, alpha)
        staged = quantize_values(v[:, :, 32:], norms, blocks)
        cfg = replace(sweet_271(), k_target_bits=2.453125, normalize_channels=alpha)
        quant, post, _ = make_online_policy_fns(cfg, norms, prior, use_decode_q=False)
        st = SimpleNamespace(extra={}, left_pad=0, prompt_len=prompt, prompt_abs_q=q0)
        cache = SimpleNamespace(layers=[SimpleNamespace(keys=x.unsqueeze(0)) for x in k])
        for p in range(count):
            sl = slice(32+128*p, 32+128*(p+1))
            for layer in range(n):
                x = k[layer:layer+1, :, sl]
                y = v[layer:layer+1, :, sl]
                kh, vh = quant(layer, p, x, y, st)
                assert torch.equal(kh, x)
                assert torch.equal(vh[0], staged[layer, :, p*128:(p+1)*128])
            assert "cal_k_map" not in st.extra
            post(cache, 0, p, 32, 128, st)
        np.testing.assert_array_equal(levels, st.extra["cal_k_map"])


def test_policy_bridge():
    check_bridge()


if __name__ == "__main__":
    import sys
    check_bridge(sys.argv[1] if len(sys.argv)>1 else "cpu")
    print("E01 calibration and V staging match rollout callbacks.")
