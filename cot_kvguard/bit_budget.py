"""Unified Dual-Accounting Bit-Budget Ledger for KV-try (CoT-KVGuard).

Computes both:
  1. Nominal Data Bits (average quantization bit-width of K and V elements);
  2. Effective Total Bits (including FP16 scale + min metadata per quantization group,
     strictly aligned with `Logitfill/exp/baselines/aime_pass1/cost_table.py`),
and Total Bytes/Token on `DeepSeek-R1-Distill-Llama-8B` (or any GQA model).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


@dataclass
class KVBudgetReport:
    name: str
    k_data_bits: float
    v_data_bits: float
    avg_kv_data_bits: float
    k_effective_bits: float
    v_effective_bits: float
    avg_kv_effective_bits: float
    bytes_per_token_history: float
    extra_table_bytes_32k: int

    def to_dict(self) -> dict:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def meta_bits_per_elem(n_bits: int, group_size: int = 32) -> float:
    """FP16 scale (16b) + FP16 zero/min (16b) = 32 bits per quantization group."""
    if n_bits >= 16:
        return 0.0
    return 32.0 / float(group_size)


def summarize_k_level_map(
    k_levels: np.ndarray,
    level_to_bits: dict[int, int] | None = None,
    group_size: int = 32,
) -> tuple[float, float]:
    """Return (k_data_bits, k_effective_bits) for a `[L, H_kv, D]` integer level map."""
    if level_to_bits is None:
        level_to_bits = {0: 2, 1: 4, 2: 8, 3: 16}
    flat = k_levels.reshape(-1)
    total = float(flat.size)
    data_b = 0.0
    eff_b = 0.0
    for code, bits in level_to_bits.items():
        cnt = float(np.sum(flat == code))
        if cnt > 0:
            data_b += cnt * bits
            eff_b += cnt * (bits + meta_bits_per_elem(bits, group_size))
    return data_b / total, eff_b / total


def summarize_v_tile32_scheme(
    n_int4_tiles_per_page: int,
    group_size: int = 32,
    total_tiles_per_page: int = 16,
) -> tuple[float, float]:
    """For a 128-token x 128-channel page partitioned into 4 token-groups (32 tok) x
    4 sorted W_O channel-blocks (32 ch) = 16 tiles of [32, 32]:
      - `n_int4_tiles_per_page` tiles are quantized at INT4 (along 32-ch block per token);
      - remaining `16 - n_int4_tiles_per_page` tiles are quantized at INT2.
    Every tile is an exact 32-channel group per token -> exact `32/32 = 1.0` meta bit/elem!
    """
    assert 0 <= n_int4_tiles_per_page <= total_tiles_per_page
    f4 = float(n_int4_tiles_per_page) / float(total_tiles_per_page)
    f2 = 1.0 - f4
    v_data = f4 * 4.0 + f2 * 2.0
    v_eff = f4 * (4.0 + meta_bits_per_elem(4, group_size)) + f2 * (2.0 + meta_bits_per_elem(2, group_size))
    return v_data, v_eff


def summarize_v_arbitrary_scheme(
    high_tok_frac: float,
    high_tok_bits: int,
    base_tier_counts: tuple[int, int, int],
    group_size: int = 32,
) -> tuple[float, float]:
    """Compute (v_data_bits, v_effective_bits) for unstructured per-token + arbitrary channel tiers.
    Includes exact partial-group metadata penalty if tier counts are not multiples of `group_size`
    plus 1 bit/token for per-head token selection bitmask when `0 < high_tok_frac < 1`.
    """
    c16, c4, c2 = base_tier_counts
    d = c16 + c4 + c2
    base_data = (c16 * 16.0 + c4 * 4.0 + c2 * 2.0) / d

    def _groups_needed(c: int) -> int:
        return (c + group_size - 1) // group_size if c > 0 else 0

    base_meta_bits_total = (_groups_needed(c4) + _groups_needed(c2)) * 32.0
    base_eff = base_data + base_meta_bits_total / d

    high_data = float(high_tok_bits)
    high_eff = high_data + meta_bits_per_elem(high_tok_bits, group_size)

    v_data = high_tok_frac * high_data + (1.0 - high_tok_frac) * base_data
    mask_overhead = (1.0 / d) if (0.0 < high_tok_frac < 1.0) else 0.0
    v_eff = high_tok_frac * high_eff + (1.0 - high_tok_frac) * base_eff + mask_overhead
    return v_data, v_eff


def build_budget_report(
    name: str,
    k_data_bits: float,
    k_eff_bits: float,
    v_data_bits: float,
    v_eff_bits: float,
    *,
    n_layers: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    extra_table_bytes_32k: int = 0,
) -> KVBudgetReport:
    avg_data = 0.5 * (k_data_bits + v_data_bits)
    avg_eff = 0.5 * (k_eff_bits + v_eff_bits)
    elems_per_tok_per_side = n_layers * n_kv_heads * head_dim
    bytes_per_tok = elems_per_tok_per_side * (k_eff_bits + v_eff_bits) / 8.0
    return KVBudgetReport(
        name=name,
        k_data_bits=k_data_bits,
        v_data_bits=v_data_bits,
        avg_kv_data_bits=avg_data,
        k_effective_bits=k_eff_bits,
        v_effective_bits=v_eff_bits,
        avg_kv_effective_bits=avg_eff,
        bytes_per_token_history=bytes_per_tok,
        extra_table_bytes_32k=extra_table_bytes_32k,
    )


def reference_baselines_llama8b(group_size: int = 32) -> dict[str, KVBudgetReport]:
    """Standard reference budgets on DeepSeek-R1-Distill-Llama-8B (L=32, H_kv=8, D=128)."""
    # 1. BF16
    bf16 = build_budget_report("BF16", 16.0, 16.0, 16.0, 16.0)
    # 2. KIVI-3 (g32): K=3b (eff 4b), V=3b (eff 4b) -> 3.00b data, 4.00b eff
    kivi3 = build_budget_report(
        "KIVI-3_g32",
        3.0,
        3.0 + meta_bits_per_elem(3, group_size),
        3.0,
        3.0 + meta_bits_per_elem(3, group_size),
    )
    # 3. MixKVQ-2.48b: K=(4 FP16, 33 INT4, 91 INT2)=2.9531b data, V=INT2=2.00b data -> avg 2.4766b data
    k_mix_data = (4 * 16.0 + 33 * 4.0 + 91 * 2.0) / 128.0
    k_mix_eff = (4 * 16.0 + 33 * 5.0 + 91 * 3.0) / 128.0
    mixkvq = build_budget_report(
        "MixKVQ-2.48b",
        k_mix_data,
        k_mix_eff,
        2.0,
        2.0 + meta_bits_per_elem(2, group_size),
        extra_table_bytes_32k=32 * 8 * 128,
    )
    return {"BF16": bf16, "KIVI-3_g32": kivi3, "MixKVQ-2.48b": mixkvq}
