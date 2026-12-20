#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
root=results/freeze
until grep -q '"state": "complete"' "$root/absolute/status.json"; do
  if grep -q '"state": "incomplete"' "$root/absolute/status.json"; then break; fi
  sleep 30
done
python -m calib.demand_drift --qwen && python -m eval.demand_summary --qwen >"$root/qwen_drift.txt" || echo 'Qwen drift probe failed'
# Paired, exclusive-device speed checks. Bound time in case of an unsupported kernel.
for length in 32768 16384; do
    timeout 1300 python -m bench.efficiency.stream_rollout --context "$length" --chunk 4 \
        --decode 2048 --repeats 5 --modes bf16 mixed bf16_128 \
        --output "$root/stream_long_${length}.json" || echo "benchmark failed for $length"
done
export AIME_CROSS=1
python -m eval.aime_watch
