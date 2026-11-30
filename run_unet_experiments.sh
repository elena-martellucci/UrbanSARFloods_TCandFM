#!/bin/bash
set -e
for seed in 0 1 2; do
  for differences in none intensity coherence both; do
    python train_unet.py --differences "$differences" --seed "$seed" --resume "$@"
    python evaluate_unet.py "checkpoints/unet_${differences}_seed${seed}/best.pt" --split val
    python evaluate_unet.py "checkpoints/unet_${differences}_seed${seed}/best.pt" --split test
  done
done
python summarise_results.py --split test
