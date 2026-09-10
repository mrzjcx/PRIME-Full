#!/usr/bin/env bash
# Systema 协议统一评估（对齐 /workspace/systema/src/run_systema_eval.py）
# 用法: bash scripts/eval_systema.sh [method1 method2 ...]
set -e
cd "$(dirname "$0")/.."
METHODS="${@:-prime_f prime gears cpa scgpt_ft nonctl-mean matching-mean}"
python /workspace/systema/src/run_systema_eval.py \
  --results_dir results \
  --data_dir /workspace/systema/data/norman2019 \
  --dataset Norman2019 \
  --methods $METHODS \
  --seeds 0 1 2 \
  --outfile results/systema_eval_prime_f.csv
