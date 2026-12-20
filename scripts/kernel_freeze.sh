#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export TZ=Asia/Shanghai HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
export PATH=/root/miniconda3/envs/cot-kvguard/bin:$PATH
root=results/freeze/kernel
mkdir -p "$root"
exec 8>"$root/queue.lock"
flock -n 8 || exit 0
deadline=$(date -d '2026-12-21 15:35' +%s)
echo "$(date -Iseconds) waiting for ablations and partial queue"
exec 9>>results/freeze/cross/queue.lock
flock -w "$((deadline-$(date +%s)))" 9 || exit 1
echo "$(date -Iseconds) exclusive lock acquired"
run_job(){
    local bound=$1
    shift
    local left=$((deadline-$(date +%s)))
    if ((left<60)); then echo 'out of time'; exit 1; fi
    if ((left<bound)); then bound=$left; fi
    echo "$(date -Iseconds) $*"
    timeout -k 20 "$bound" python -u -m "$@"
}
run_job 150 tests.test_policy_bridge cuda
run_job 150 tests.test_prefill_batch --cuda
run_job 150 tests.test_mixed_stream
run_job 180 tests.test_refresh_attention
touch "$root/verified"
failed=0
for context in 32768 16384 8192; do
    out="$root/calibrated_${context}.json"
    if ! run_job 1300 bench.efficiency.stream_rollout --context "$context" --modes bf16 bf16_128 refresh --decode 2048 --repeats 5 --output "$out"; then
        echo "retry $context"
        run_job 1300 bench.efficiency.stream_rollout --context "$context" --modes bf16 bf16_128 refresh --decode 2048 --repeats 5 --output "$out" || failed=1
    fi
    python -m eval.kernel_summary
done
if ((failed==0)); then touch "$root/complete"; fi
echo "$(date -Iseconds) finished failures=$failed"
exit "$failed"
