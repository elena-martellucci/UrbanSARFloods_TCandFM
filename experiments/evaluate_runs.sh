#!/bin/bash
set -e
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then
  echo "Usage: ./experiments/evaluate_runs.sh unet_none_seed0 terramind_none_seed0 ..."
  exit 1
fi
for run in "$@"; do
  python -m experiments.evaluate "checkpoints/$run/best.pt" --split val
  python -m experiments.evaluate "checkpoints/$run/best.pt" --split test
  python -m experiments.evaluate "checkpoints/$run/last.pt" --split val
  python -m experiments.evaluate "checkpoints/$run/last.pt" --split test
  python -m experiments.choose_cutoff "checkpoints/$run/last.pt"
  python -m experiments.evaluate "checkpoints/$run/last.pt" --split val --cutoff
  python -m experiments.evaluate "checkpoints/$run/last.pt" --split test --cutoff
done
python -m analysis.summarise_results --split test
python -m analysis.summarise_results --split test --last
python -m analysis.summarise_results --split test --cutoff
