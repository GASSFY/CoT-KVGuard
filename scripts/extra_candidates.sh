#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/envs/cot-kvguard/bin:$PATH OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TZ=Asia/Shanghai
root=results/baseline/extra_candidates
mkdir -p "$root"
exec 8>>"$root/queue.lock"
flock -n 8 || exit 1
exec >>"$root/run.log" 2>&1
PYTHONPATH=/root/.local/share/kvguard-mathjudge CUDA_VISIBLE_DEVICES='' python -u -m eval.extra_candidates scores 8>&- >>"$root/score.log" 2>&1 &
scorer=$!
trap 'kill "$scorer" 2>/dev/null || true' EXIT
for attempt in 1 2 3; do
    test ! -e "$root/pause" || exit 0
    echo "$(date -Iseconds) attempt $attempt"
    if python -u -m eval.extra_candidates generate; then break; fi
    if [ "$attempt" = 3 ]; then exit 1; fi
    sleep 20
done
test ! -e "$root/pause" || exit 0
if ! wait "$scorer"; then
    PYTHONPATH=/root/.local/share/kvguard-mathjudge CUDA_VISIBLE_DEVICES='' python -u -m eval.extra_candidates scores >>"$root/score.log" 2>&1
fi
trap - EXIT
echo "$(date -Iseconds) finished"
