#!/usr/bin/env bash
# Run from an activated environment. Keep the candidate GPU queue exclusive.
set -euo pipefail
cd "$(dirname "$0")/.."
root=results/system/sealed_248
queue=results/baseline/extra_candidates
mkdir -p "$root" "$queue"
exec 9>>"$root/benchmark.lock"
flock -n 9 || exit 1
exec 8>>"$queue/queue.lock"
echo "$(date -Is) Waiting for the baseline queue"
flock 8
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 30; done
echo "$(date -Is) Starting isolated GPU checks"
python -m tests.test_policy_bridge cuda
python -m tests.test_prefill_batch --cuda
python -m tests.test_mixed_stream
python -m tests.test_refresh_attention
touch "$root/verified"
for length in 8192 16384 32768; do
    output="$root/calibrated_${length}.json"
    echo "$(date -Is) Measuring $length"
    python -u -m bench.efficiency.stream_rollout --context "$length" --chunk 4 \
        --modes bf16 bf16_128 long_range refresh --decode 2048 --repeats 5 --output "$output"
    python -m eval.kernel_summary
done
echo "$(date -Is) Measurements complete"
