#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/envs/cot-kvguard/bin:$PATH OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
root=results/baseline/llama
mkdir -p "$root"
exec 8>>"$root/watch.lock"
flock -n 8 || exit 1
exec >>"$root/run.log" 2>&1
for attempt in 1 2 3 4; do
    echo "$(date -Iseconds) attempt $attempt"
    python -u -m eval.llama_baseline &
    worker=$!
    while kill -0 "$worker" 2>/dev/null; do
        if (( $(date +%s) - $(stat -c %Y "$root/run.log") > 1200 )); then
            echo "stalled $worker"
            kill -TERM "$worker" || true
            sleep 15
            kill -KILL "$worker" 2>/dev/null || true
        fi
        sleep 15
    done
    if wait "$worker"; then exit 0; fi
    sleep 20
done
echo "incomplete after retries"
exit 1
