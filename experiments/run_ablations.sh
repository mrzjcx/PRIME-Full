#!/usr/bin/env bash
# 消融 + 敏感性实验（Norman2019 split0，30 epochs，v2 基线）
# 用法: bash experiments/run_ablations.sh [GPU]
set -e
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
EP=${EP:-30}

run() {
  local name="$1"; shift
  echo "===== $name ====="
  python -u -m prime.train --dataset norman2019 --seed 0 --method "$name" \
    --device "$DEV" --epochs "$EP" --use-pert-go 0 "$@" 2>&1 \
    | tee "results/train_${name}.log" | grep -E 'Epoch|=====|corr_all|完成' | tail -14
}

# ── 消融 ─────────────────────────────────────────────
run prime_f                    # 全模型（对照）
run abl_noPPI     --use-ppi 0
run abl_noGO      --use-go 0
run abl_noCoexpr  --use-coexpr 0
run abl_noAlpha   --use-alpha 0
run abl_noDiff    --use-pert-ppi 0

# ── 敏感性 ───────────────────────────────────────────
run sens_lamppi005 --lambda-ppi 0.05
run sens_lamppi03  --lambda-ppi 0.3
run sens_K50       --k-sparse 50
run sens_K200      --k-sparse 200
run sens_lamd02    --lambda-d 0.2
run sens_lamd10    --lambda-d 1.0
