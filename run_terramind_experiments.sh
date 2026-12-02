#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_terramind_experiments.sh none 0
#        ./run_terramind_experiments.sh intensity 0

DIFFERENCES="${1:?Specify none or intensity}"
SEED="${2:?Specify seed}"

if [[ "$DIFFERENCES" != "none" && "$DIFFERENCES" != "intensity" ]]; then
    echo "Differences must be none or intensity"
    exit 1
fi

python train_terramind.py \
    --differences "$DIFFERENCES" \
    --seed "$SEED" \
    --epochs 100 \
    --batch-size 12 \
    --class-weights 1 7.36 51.85 \
    --name "terramind_${DIFFERENCES}_seed${SEED}" \
    --resume
