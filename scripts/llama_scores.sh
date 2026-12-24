#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/root/.local/share/kvguard-mathjudge
exec /root/miniconda3/envs/cot-kvguard/bin/python -u -m eval.llama_scores >> results/baseline/llama/score.log 2>&1
