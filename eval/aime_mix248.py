"""MixKVQ-style 2.4765625-bit baseline for the shared BF16 AIME rollout.

Like MixKVQ's prefill manager, rank channels separately per KV head using
all prompt queries and only non-sink prompt keys. The unquantized tier
retains the shared model's BF16 dtype. This is a fake-quant evaluation,
not the standalone MixKVQ packed FP16 serving engine.
"""
from cot_kvguard.cot_kvguard import build_k_level_map, quantize_k_by_level_map
from cot_kvguard.quant_ops import quantize_v_uniform


def make_mix248():
    """Return (prefix/suffix callback, post-page callback, rollout flags).

    Use batch=1, sink=32, page_size=128. Short AIME prompts can end before
    page 0 seals. Never take the K range from that page: it contains decode
    tokens and would leak future statistics into the fixed prompt layout.
    """
    def quant_page(l_idx, p_idx, k_slice, v_slice, st):
        levels = st.extra.get("mix248_levels")
        if levels is None:
            if st.prompt_len <= 32 or st.extra["prompt_q_cnt"] != st.prompt_len:
                raise ValueError("Mix248 requires complete prompt statistics and non-sink keys")
            if st.prompt_abs_q.shape[-1] != 128:
                raise ValueError("Mix248 requires head dimension 128 for the 4/33/91 split")
            levels = build_k_level_map(
                st.prompt_abs_q, st.extra["init_k_range"], kh_mode="equal",
                target_k_bits=2.953125, use_fp16_top_tier=True,
            )
            st.extra["mix248_levels"] = levels
        return (
            quantize_k_by_level_map(k_slice, levels[l_idx], group_size=32),
            quantize_v_uniform(v_slice, 2, group_size=32),
        )

    return quant_page, None, dict(
        track_online_q_ema=False, online_q_max_step=0, track_online_attn_hits=False,
    )
