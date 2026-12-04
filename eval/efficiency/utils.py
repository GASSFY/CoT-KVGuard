from __future__ import annotations

import time
from collections.abc import Callable

import torch


def benchmark_cuda(
    func: Callable[[], None],
    *,
    warmup_steps: int = 3,
    measure_steps: int = 10,
) -> tuple[float, float]:
    """Return average milliseconds and peak allocated MiB for a CUDA callable."""
    for _ in range(warmup_steps):
        func()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(measure_steps):
        func()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / measure_steps, torch.cuda.max_memory_allocated() / 2**20


def benchmark_wall(func: Callable[[], None], *, warmup_steps: int = 1) -> float:
    """Return synchronized wall-clock milliseconds for one end-to-end call."""
    for _ in range(warmup_steps):
        func()
    torch.cuda.synchronize()
    start = time.perf_counter()
    func()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0
