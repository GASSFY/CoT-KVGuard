"""Orchestrate paper Exp1–Exp3 jobs. Resume-safe; does not invent results."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
EVAL = ROOT / "tests/rpkv/evaluation"
PAPER = ROOT / "tests/rpkv/results/paper"


def run(cmd: list[str]) -> int:
    print("RUN:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("iso", "tf_exp1", "tf_exp2", "tf_long", "aime", "gsm8k", "bootstrap", "all"),
        default="all",
    )
    args = parser.parse_args()
    PAPER.mkdir(parents=True, exist_ok=True)

    if args.stage in ("iso", "all"):
        from tests.rpkv.algorithms.sweet_ablations import verify_iso_budget_labels
        path = PAPER / "iso_budget.json"
        path.write_text(json.dumps(verify_iso_budget_labels(), indent=2), encoding="utf-8")
        print("wrote", path)

    exp1 = ["Full", "K1", "K2", "V1", "V2"]
    exp2 = ["BF16", "K-only", "V-only", "KV"]

    if args.stage in ("tf_exp1", "all"):
        for exp in exp1:
            rc = run([PY, str(EVAL / "run_paper_tf.py"), "--exp", exp, "--n", "24"])
            if rc != 0:
                raise SystemExit(rc)

    if args.stage in ("tf_exp2", "all"):
        for exp in exp2:
            if exp == "KV":
                continue  # symlink/reuse Full
            rc = run([PY, str(EVAL / "run_paper_tf.py"), "--exp", exp, "--n", "24"])
            if rc != 0:
                raise SystemExit(rc)
        # Ensure KV points at Full
        rc = run([PY, str(EVAL / "run_paper_tf.py"), "--exp", "Full", "--n", "24"])
        if rc != 0:
            raise SystemExit(rc)

    if args.stage in ("tf_long", "all"):
        for exp in ("Full", "BF16"):
            rc = run([
                PY, str(EVAL / "run_paper_tf.py"), "--exp", exp, "--n", "8",
                "--max-cal-len", "8192", "--no-reuse-a0-for-full",
                "--out-root", str(PAPER / "longctx"),
            ])
            # out-root/longctx/Full/... — adjust: run_paper_tf uses out_root/exp/
            if rc != 0:
                raise SystemExit(rc)

    if args.stage in ("aime", "all"):
        # Full aime2025 reuse + aime2024; K-only/V-only aime2025
        full_2025 = PAPER / "Full" / "aime_aime2025"
        rc = run([
            PY, str(EVAL / "run_paper_online.py"), "--task", "aime",
            "--exp", "Full", "--dataset", "aime2025", "--n", "20",
        ])
        if rc != 0:
            raise SystemExit(rc)
        rc = run([
            PY, str(EVAL / "run_paper_online.py"), "--task", "aime",
            "--exp", "Full", "--dataset", "aime2024", "--n", "20", "--no-reuse-a0",
        ])
        if rc != 0:
            raise SystemExit(rc)
        for exp in ("K-only", "V-only", "BF16"):
            cmd = [
                PY, str(EVAL / "run_paper_online.py"), "--task", "aime",
                "--exp", exp, "--dataset", "aime2025", "--n", "20",
            ]
            if full_2025.exists():
                cmd += ["--ref-dir", str(full_2025)]
            elif (ROOT / "tests/rpkv/results/A0/aime_paired").exists():
                cmd += ["--ref-dir", str(ROOT / "tests/rpkv/results/A0/aime_paired")]
            rc = run(cmd)
            if rc != 0:
                raise SystemExit(rc)

    if args.stage in ("gsm8k", "all"):
        for exp in ("Full", "BF16"):
            rc = run([
                PY, str(EVAL / "run_paper_online.py"), "--task", "gsm8k",
                "--exp", exp, "--n", "32", "--max-new-tokens", "2048",
            ])
            if rc != 0:
                raise SystemExit(rc)

    if args.stage in ("bootstrap", "all"):
        for exp in exp1 + ["BF16", "K-only", "V-only"]:
            tf = PAPER / exp / "teacher_forcing"
            if (tf / "samples").exists():
                run([PY, str(EVAL / "tf_bootstrap.py"), "--tf-dir", str(tf)])


if __name__ == "__main__":
    main()
