"""Frozen algorithm settings used for the reported 2.71-bit configuration."""

from .cot_kvguard import CoTKVGuardConfig


def sweet_271() -> CoTKVGuardConfig:
    return CoTKVGuardConfig(
        name="CoT-KVGuard-2.71b",
        budget_tier="sweet_271",
        kh_mode="offline_prior",
        kc_mode="tcal_refresh",
        vp_mode="write_payload",
        t_cal=512,
        k_target_bits=2.92,
        v_int4_tiles=4,
        k_int8_frac=0.02,
        group_size=32,
    )
