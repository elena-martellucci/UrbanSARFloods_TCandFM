"""Confusion matrices, class scores, the flooded-urban decision rule, and the names and columns of the result files."""

import json
from pathlib import Path

import numpy as np

CLASS_NAMES = ("NF", "FO", "FU")
SCORE_COLUMNS = ("FU_f1", "FU_precision", "FU_recall", "FO_f1", "NF_f1", "macro_f1")
HISTORY_COLUMNS = ("epoch", "train_loss", "seconds") + tuple(f"val_{column}" for column in SCORE_COLUMNS)


def confusion_matrix(labels, predictions, ignore_label=255):
    valid = labels != ignore_label
    return np.bincount(3 * labels[valid] + predictions[valid], minlength=9).reshape(3, 3)


def scores(confusion):
    confusion = np.asarray(confusion, dtype=np.float64)
    hits = np.diag(confusion)
    labelled = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = hits / predicted
        recall = hits / labelled
        f1 = 2 * hits / (labelled + predicted)
    result = {"macro_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan")}
    for index, name in enumerate(CLASS_NAMES):
        result[f"{name}_f1"] = float(f1[index])
        result[f"{name}_precision"] = float(precision[index])
        result[f"{name}_recall"] = float(recall[index])
    return result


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
        raise SystemExit(f"{path} is missing. Run python -m experiments.choose_cutoff {checkpoint} first.")
    chosen = json.loads(path.read_text())
    if chosen["epoch"] != state["epoch"]:
        raise SystemExit(f"{path} was chosen at epoch {chosen['epoch']}, but {checkpoint} is at epoch"
                         f" {state['epoch']}. Run python -m experiments.choose_cutoff {checkpoint} again.")
    return chosen["cutoff"]


def evaluation_name(split, checkpoint, cutoff):
    if cutoff:
        return f"{split}_cutoff"
    stem = Path(checkpoint).stem
    return split if stem == "best" else f"{split}_{stem}"


def add_evaluation_choice(parser):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--last", action="store_true",
                        help="Use the evaluations of the final epoch with the highest class")
    choice.add_argument("--cutoff", action="store_true",
                        help="Use the evaluations of the final epoch with the chosen flooded-urban cut-off")


def chosen_evaluation(args):
    if args.cutoff:
        return f"{args.split}_cutoff", "final epoch, chosen cut-off"
    if args.last:
        return f"{args.split}_last", "final epoch, highest class"
    return args.split, "best epoch, highest class"
