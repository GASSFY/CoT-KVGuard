#!/usr/bin/env bash
set -eu
shopt -s nullglob
cd "$(dirname "$0")/.."
export TZ=Asia/Shanghai OMP_NUM_THREADS=2
root=results/freeze
exec 8>"$root/audit.lock"
flock -n 8 || exit 0
while true; do
    now=$(date +%Y%m%d%H%M)
    if [[ $now -ge 202612211130 ]] && ! grep -qs '"state": "complete"' "$root/partial/status.json"; then
        touch "$root/partial/stop_after_item"
    fi
    if python -m eval.nonbaseline_audit && python -m eval.kernel_summary; then
        for mark in 202612211400 202612211550; do
            dest="$root/lock_$mark"
            if [[ $now -ge $mark && ! -d "$dest" ]]; then
                tmp=$(mktemp -d "$root/lock.XXXXXX")
                cp paper/{非基线消融,内核冻结}.md "$tmp/"
                python -m eval.freeze_report > "$tmp/pairs.txt"
                for group in absolute cross partial; do
                    if [[ -e "$root/$group/status.json" ]]; then
                        cp "$root/$group/status.json" "$tmp/$group.json"
                    fi
                done
                cp -r "$root/kernel" "$tmp/"
                cp "$root"/qwen_{horizon,drift}.json results/{precision_horizon,demand_drift}.json "$tmp/"
                tar -czf "$tmp/code.tar.gz" --exclude='__pycache__' --exclude='*.pyc' cot_kvguard bench/efficiency eval/*.py calib/*.py tests/*.py scripts/*.sh
                sha256sum artifacts/offline_head_prior.pt "$root/"*.pt "$root"/{absolute,cross,partial}/*/*.json results/aime60_round{1,2,3,4}/*/*.json results/aime60_round3/*/*/*.json > "$tmp/input.sha256"
                date -Iseconds > "$tmp/time.txt"
                mv "$tmp" "$dest"
                echo "Saved $dest"
            fi
        done
        if [[ $now -ge 202612211550 ]]; then break; fi
    fi
    sleep 120
done
