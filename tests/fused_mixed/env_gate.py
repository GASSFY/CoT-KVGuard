"""Day-1 system environment gate. SM120 compile failure stops kernel work only."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import torch


def triton_add_kernel(n: int = 1024) -> dict:
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(y_ptr + offs, x + 1, mask=mask)

    x = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 128),)](x, y, n, BLOCK=128)
    torch.cuda.synchronize()
    ok = bool(torch.equal(y, x + 1))
    return {"ok": ok, "triton": triton.__version__, "n": n}


def tool_status(name: str) -> str:
    from shutil import which
    return which(name) or "not_collected"


def run_gate(out_path: Path | None = None) -> dict:
    report: dict = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if not torch.cuda.is_available():
        report["status"] = "fail"
        report["reason"] = "cuda_unavailable"
        return report
    report["device_name"] = torch.cuda.get_device_name()
    report["capability"] = list(torch.cuda.get_device_capability())
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    report["gpu_total_bytes"] = int(total)
    report["gpu_free_bytes"] = int(free)
    report["gpu_total_gb"] = total / 1024 ** 3
    report["ncu"] = tool_status("ncu")
    report["nsys"] = tool_status("nsys")
    cap = tuple(torch.cuda.get_device_capability())
    report["sm120"] = cap == (12, 0)
    if cap != (12, 0):
        report["status"] = "fail"
        report["reason"] = f"expected SM120 (12,0), got {cap}"
        return report
    try:
        report["triton_add"] = triton_add_kernel()
        report["triton_ok"] = report["triton_add"]["ok"]
        report["status"] = "pass" if report["triton_ok"] else "fail"
        if not report["triton_ok"]:
            report["reason"] = "triton_add_mismatch"
    except Exception as exc:
        report["status"] = "triton_compile_fail"
        report["reason"] = str(exc)
        report["traceback"] = traceback.format_exc()
        report["triton_ok"] = False
        report["kernel_dev_allowed"] = False
        report["algorithm_track_continues"] = True
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    path = Path("tests/fused_mixed/artifacts/env_gate.json")
    rep = run_gate(path)
    print(json.dumps(rep, indent=2)[:4000])
    if rep.get("status") != "pass":
        raise SystemExit(1)
