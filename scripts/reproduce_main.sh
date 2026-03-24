#!/usr/bin/env bash
set -euo pipefail

# Minimal reproduction: main MAE degradation figure (Weather/ETTm2, Transformer/SAITS)
SEEDS=${SEEDS:-"1"}
DATASETS="weather ETTm2"
BACKBONES="transformer saits"

for ds in $DATASETS; do
  for bb in $BACKBONES; do
    python scripts/train.py --config configs/${bb}/base.yaml --dataset ${ds} --seeds ${SEEDS}
    python scripts/train.py --config configs/${bb}/same_rate.yaml --dataset ${ds} --seeds ${SEEDS}
    python scripts/train.py --config configs/${bb}/cross_rate.yaml --dataset ${ds} --seeds ${SEEDS}
  done
done

python scripts/eval.py --config configs/eval/mae_degradation.yaml \
  --set metrics_root=outputs/metrics \
  --set out_png=outputs/figs/task_degradation_2x2.png

echo "[DONE] outputs/figs/task_degradation_2x2.png"
