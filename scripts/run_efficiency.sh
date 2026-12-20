#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m bench.efficiency.benchmark_fake_quant \
  --context-lengths 2048 4096 8192 \
  --decode-tokens 32 \
  --output-dir results/efficiency
