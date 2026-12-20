"""Lazy loader for the native packed KV CUDA kernel."""
from __future__ import annotations

from pathlib import Path
import torch

_module = None


def load_cuda_kernel():
    global _module
    if _module is not None:
        return _module
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    from torch.utils.cpp_extension import load
    root = Path(__file__).resolve().parent
    _module = load(
        name="cot_kvguard_packed_decode_cuda_ieee",
        sources=[str(root / "packed_decode_cuda.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        with_cuda=True,
        verbose=False,
    )
    return _module


def cuda_decode(q: torch.Tensor, key_page, value_page) -> torch.Tensor:
    if key_page.bits not in (2, 4):
        raise ValueError("native kernel currently supports INT2/INT4")
    mod = load_cuda_kernel()
    return mod.packed_decode(
        q, key_page.codes, key_page.minimum, key_page.scale,
        value_page.codes, value_page.minimum, value_page.scale,
        key_page.shape[1], key_page.bits,
    )


def cuda_decode_v_tiles(v_page) -> torch.Tensor:
    mod = load_cuda_kernel()
    codes, mins, scales, bits = v_page.cuda_buffers()
    return mod.decode_v_tiles(codes, mins, scales, bits)


def cuda_decode_algorithm_layout(q: torch.Tensor, k_page, v_page) -> torch.Tensor:
    """Experimental algorithm-layout attention, without BF16 KV expansion."""
    mod = load_cuda_kernel()
    kc, km, ks, kbits = k_page.cuda_buffers()
    vc, vm, vs, vbits = v_page.cuda_buffers()
    return mod.mixed_affine_decode(
        q, kc, km, ks, kbits, vc, vm, vs, vbits, k_page.shape[1],
    )

