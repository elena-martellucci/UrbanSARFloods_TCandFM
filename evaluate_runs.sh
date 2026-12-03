#!/bin/bash
set -e
if [ $# -eq 0 ]; then
  echo "Usage: ./evaluate_runs.sh unet_none_seed0 terramind_none_seed0 ..."
  exit 1
fi
for run in "$@"; do
  evaluate=evaluate_unet.py
  if [[ "$run" == terramind_* ]]; then
    evaluate=evaluate_terramind.py
  fi
  python "$evaluate" "checkpoints/$run/best.pt" --split val
  python "$evaluate" "checkpoints/$run/best.pt" --split test
  python "$evaluate" "checkpoints/$run/last.pt" --split val
  python "$evaluate" "checkpoints/$run/last.pt" --split test
  python choose_cutoff.py "checkpoints/$run/last.pt"
  python "$evaluate" "checkpoints/$run/last.pt" --split val --cutoff
  python "$evaluate" "checkpoints/$run/last.pt" --split test --cutoff
done
python summarise_results.py --split test
python summarise_results.py --split test --last
python summarise_results.py --split test --cutoff
