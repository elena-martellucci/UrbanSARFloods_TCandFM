#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_terramind_experiments.sh none 0
#        ./run_terramind_experiments.sh intensity 0
#        ./run_terramind_experiments.sh coherence 0
#        ./run_terramind_experiments.sh none 0 random

DIFFERENCES="${1:?Specify none, intensity, coherence or both}"
SEED="${2:?Specify seed}"
WEIGHTS="${3:-pretrained}"

if [[ ! "$DIFFERENCES" =~ ^(none|intensity|coherence|both)$ ]]; then
    echo "Differences must be none, intensity, coherence or both"
    exit 1
fi

python train_terramind.py \
    --differences "$DIFFERENCES" \
    --seed "$SEED" \
    --encoder-weights "$WEIGHTS" \
    --epochs 100 \
    --batch-size 12 \
    --class-weights 1 7.36 51.85 \
    --resume
