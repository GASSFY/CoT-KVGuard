"""Orchestrate P1 quality jobs. Prints exact commands; does not invent results."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
EVAL = ROOT / "tests/rpkv/evaluation"

# Default AIME coverage when time-limited: A0, A1, A3
DEFAULT_TF = ["A0", "A1-delayed", "A1", "A2-floor", "A2", "A3", "A1-delayed-prompt-range"]
DEFAULT_GSM = ["A0", "A1-delayed", "A1", "A2-floor", "A2", "A3"]
DEFAULT_LONG = ["A0", "A1", "A3"]
DEFAULT_AIME = ["A0", "A1", "A3"]


def run(cmd: list[str]) -> int:
    print("RUN:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("tf", "gsm8k", "long", "aime", "all"), default="tf")
    parser.add_argument("--exps", nargs="*")
    args = parser.parse_args()

    if args.stage in ("tf", "all"):
        for exp in (args.exps or DEFAULT_TF):
            rc = run([PY, str(EVAL / "run_teacher_forcing.py"), "--exp", exp, "--n", "24"])
            if rc != 0:
                raise SystemExit(rc)
    if args.stage in ("gsm8k", "all"):
        for exp in (args.exps or DEFAULT_GSM):
            rc = run([PY, str(EVAL / "run_gsm8k.py"), "--exp", exp, "--n", "32", "--max-new-tokens", "256"])
            if rc != 0:
                raise SystemExit(rc)
    if args.stage in ("long", "all"):
        for exp in (args.exps or DEFAULT_LONG):
            rc = run([PY, str(EVAL / "run_long_cot.py"), "--exp", exp, "--n", "8", "--max-new-tokens", "1024"])
            if rc != 0:
                raise SystemExit(rc)
    if args.stage in ("aime", "all"):
        a0_dir = ROOT / "tests/rpkv/results/A0/aime_paired"
        for exp in (args.exps or DEFAULT_AIME):
            cmd = [PY, str(EVAL / "run_aime_paired.py"), "--exp", exp, "--n", "20"]
            if exp != "A0" and a0_dir.exists():
                cmd += ["--a0-dir", str(a0_dir)]
            rc = run(cmd)
            if rc != 0:
                raise SystemExit(rc)


if __name__ == "__main__":
    main()
