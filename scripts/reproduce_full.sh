#!/usr/bin/env bash
set -euo pipefail

# Full reproduction: all datasets, all backbones, 3 seeds
SEEDS=${SEEDS:-"1,2,3"}
DATASETS=${DATASETS:-"ETTh1 ETTh2 ETTm1 ETTm2 weather electricity traffic exchange_rate pems_bay illness metr_la"}
BACKBONES=${BACKBONES:-"transformer saits itransformer timemixer timesnet tcn dlinear"}

for ds in $DATASETS; do
  for bb in $BACKBONES; do
    python scripts/train.py --config configs/${bb}/base.yaml --dataset ${ds} --seeds ${SEEDS}
    python scripts/train.py --config configs/${bb}/same_rate.yaml --dataset ${ds} --seeds ${SEEDS}
    python scripts/train.py --config configs/${bb}/cross_rate.yaml --dataset ${ds} --seeds ${SEEDS}
  done
done

echo "[DONE] metrics in outputs/metrics"
