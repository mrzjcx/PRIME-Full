#!/usr/bin/env bash
# 消融实验矩阵（Norman2019 split 0）
# 用法: bash experiments/ablation_seed0.sh
set -e
cd "$(dirname "$0")/.."
DEV=${DEV:-cuda:0}
EP=${EP:-20}

run() {  # name + 额外参数
  local name="$1"; shift
  echo "===== 消融: $name ====="
  python -u -m prime.train --dataset norman2019 --seed 0 --method "$name" \
    --device "$DEV" --epochs "$EP" "$@" 2>&1 | tee "results/train_abl_${name}.log" | tail -12
}

# 全模型（基准）
run prime_f
# 单组件消融
run prime_f_noPPI    --use-ppi 0
run prime_f_noGO     --use-go 0
run prime_f_noCoexpr --use-coexpr 0
run prime_f_noAlpha  --use-alpha 0
run prime_f_noDiff   --use-pert-ppi 0
run prime_f_noFilm   --num-pert-ppi-layers 0   # 备注: 同 noDiff，占位
