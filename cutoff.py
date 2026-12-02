"""Flooded-urban decision cut-off shared by the cut-off search and the evaluation scripts."""

import json
from pathlib import Path


def predict(logits, cutoff=None):
    if cutoff is None:
        return logits.argmax(dim=1)
    other_score, other_class = logits[:, :2].max(dim=1)
    return other_class.masked_fill(logits[:, 2] - other_score >= cutoff, 2)


def cutoff_file(checkpoint, config):
    return Path("results/runs") / config["name"] / f"cutoff_{Path(checkpoint).stem}.json"


def chosen_cutoff(checkpoint, state):
    path = cutoff_file(checkpoint, state["config"])
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run choose_cutoff.py {checkpoint} first.")
    chosen = json.loads(path.read_text())
    if chosen["epoch"] != state["epoch"]:
        raise SystemExit(f"{path} was chosen at epoch {chosen['epoch']}, but {checkpoint} is at epoch"
                         f" {state['epoch']}. Run choose_cutoff.py {checkpoint} again.")
    return chosen["cutoff"]
