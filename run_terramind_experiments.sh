#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_terramind_experiments.sh none 0
#        ./run_terramind_experiments.sh intensity 0
#        ./run_terramind_experiments.sh coherence 0

DIFFERENCES="${1:?Specify none, intensity, coherence or both}"
SEED="${2:?Specify seed}"

if [[ ! "$DIFFERENCES" =~ ^(none|intensity|coherence|both)$ ]]; then
    echo "Differences must be none, intensity, coherence or both"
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
