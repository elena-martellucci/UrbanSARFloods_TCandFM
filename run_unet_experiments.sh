#!/bin/bash
set -e
for differences in none intensity coherence both; do
  for seed in 0 1 2; do
    python train_unet.py --differences "$differences" --seed "$seed" --resume "$@"
    ./evaluate_runs.sh "unet_${differences}_seed${seed}"
  done
done
