"""Actual KV byte accounting from live tensors. No theoretical bit-width shortcuts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import torch

from .k_permutation import KPermutation
from .k_segment_pack import PackedKPage
from .v_plane_pack import PackedVPage


def tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def tensors_bytes(ts: Iterable[torch.Tensor | None]) -> int:
    total = 0
    for t in ts:
        if t is None:
            continue
        total += tensor_bytes(t)
    return total


@dataclass
class StorageReport:
    k_payload: int
    k_scale: int
    k_zero: int
    v_payload: int
    v_scale: int
    v_zero: int
    descriptor: int
    padding: int
    permutation_once: int
    n_k_elements: int
    n_v_elements: int
    n_pages: int

    @property
    def k_total(self) -> int:
        return self.k_payload + self.k_scale + self.k_zero

    @property
    def v_total(self) -> int:
        return self.v_payload + self.v_scale + self.v_zero

    @property
    def total(self) -> int:
        return self.k_total + self.v_total + self.descriptor + self.padding + self.permutation_once

    @property
    def k_effective_bits(self) -> float:
        return 8.0 * self.k_total / max(self.n_k_elements, 1)

    @property
    def v_effective_bits(self) -> float:
        return 8.0 * self.v_total / max(self.n_v_elements, 1)

    @property
    def kv_effective_bits(self) -> float:
        return 8.0 * (self.k_total + self.v_total) / max(self.n_k_elements + self.n_v_elements, 1)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(
            {
                "k_total": self.k_total,
                "v_total": self.v_total,
                "total": self.total,
                "k_effective_bits": self.k_effective_bits,
                "v_effective_bits": self.v_effective_bits,
                "kv_effective_bits": self.kv_effective_bits,
            }
        )
        return d


def account_packed_kv(
    k_pages: list[PackedKPage],
    v_pages: list[PackedVPage],
    permutation: KPermutation | None = None,
    extra_descriptor: Iterable[torch.Tensor] = (),
) -> StorageReport:
    if len(k_pages) != len(v_pages):
        raise ValueError("K and V page counts must match")
    k_payload = k_scale = k_zero = 0
    v_payload = v_scale = v_zero = 0
    n_k = n_v = 0
    for kp, vp in zip(k_pages, v_pages):
        k_payload += tensors_bytes((kp.codes2, kp.codes4, kp.codes8))
        k_zero += tensors_bytes((kp.min2, kp.min4, kp.min8))
        k_scale += tensors_bytes((kp.scale2, kp.scale4, kp.scale8))
        v_payload += tensors_bytes((vp.codes2, vp.codes4))
        v_zero += tensors_bytes((vp.min2, vp.min4))
        v_scale += tensors_bytes((vp.scale2, vp.scale4))
        b, h, t, d = kp.shape
        n_k += b * h * kp.valid_tokens * d
        n_v += 1 * vp.codes2.shape[0] * 128 * 128
    desc = tensors_bytes([p.mask_u16 for p in v_pages])
    desc += tensors_bytes(list(extra_descriptor))
    perm_bytes = 0
    if permutation is not None:
        perm_bytes = tensors_bytes((permutation.perm, permutation.invperm, permutation.n_int2, permutation.n_int4, permutation.n_int8))
        if v_pages:
            perm_bytes += tensors_bytes((v_pages[0].wo_perm, v_pages[0].wo_invperm))
    return StorageReport(
        k_payload=k_payload,
        k_scale=k_scale,
        k_zero=k_zero,
        v_payload=v_payload,
        v_scale=v_scale,
        v_zero=v_zero,
        descriptor=desc,
        padding=0,
        permutation_once=perm_bytes,
        n_k_elements=n_k,
        n_v_elements=n_v,
        n_pages=len(k_pages),
    )
