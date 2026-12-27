#!/bin/bash
set -e
cd "$(dirname "$0")/.."
for differences in none intensity coherence; do
  for seed in 0 1 2; do
    python -m experiments.train_unet --differences "$differences" --seed "$seed" --resume "$@"
    ./experiments/evaluate_runs.sh "unet_${differences}_seed${seed}"
  done
done
