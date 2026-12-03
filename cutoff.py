"""Decision rules and result file names shared by the cut-off search, the evaluation and the summary scripts."""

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
