#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export TZ=Asia/Shanghai
root=results/freeze
while true; do
    now=$(date +%Y%m%d%H%M)
    tmp="$root/live.$$.tmp"
    date > "$tmp"
    if python -m eval.freeze_report >> "$tmp"; then
        mv "$tmp" "$root/live.txt"
        for mark in 202612210000 202612211400 202612211600 202612222200; do
            if [[ $now -ge $mark && ! -e "$root/$mark.txt" ]]; then
                cp "$root/live.txt" "$root/$mark.txt"
            fi
        done
    fi
    if [[ $now -ge 202612222200 ]]; then break; fi
    sleep 120
done
