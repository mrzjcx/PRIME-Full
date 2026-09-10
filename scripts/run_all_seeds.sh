#!/usr/bin/env bash
# 多 seed 训练调度（GPU0: seed0, GPU1: seed1, GPU0: seed2 顺序执行；或按需并行）
# 用法: bash scripts/run_all_seeds.sh [--dataset norman2019] [--method prime_f]
set -e
cd "$(dirname "$0")/.."
DATASET=${DATASET:-norman2019}
METHOD=${METHOD:-prime_f}
for seed in 0 1 2; do
  python -u -m prime.train --dataset "$DATASET" --seed "$seed" \
    --method "$METHOD" --device cuda:$((seed % 2)) 2>&1 \
    | tee "results/train_${DATASET}_seed${seed}.log"
done
