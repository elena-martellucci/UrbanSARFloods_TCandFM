"""Compare the flooded-urban hits, false alarms and misses of all evaluated runs tile by tile."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from cutoff import add_evaluation_choice, chosen_evaluation
from temporal_features import CHANNELS

COUNTS = ("FU_hits", "FU_false_alarms", "FU_misses")
AREAS = (("Under 500 pixels", 1, 500), ("500 to 5,000 pixels", 500, 5000), ("Over 5,000 pixels", 5000, np.inf))


def event_of(tile):
    return re.sub(r"_\d$", "", tile.split("_ID_")[0])


def load_tiles(runs, stem):
    names = None
    counts = {}
    for path in sorted(Path(runs).glob(f"*/{stem}.json")):
        run = json.loads(path.read_text())
        with open(path.with_name(f"{stem}_tiles.csv"), newline="") as file:
            rows = list(csv.DictReader(file))
        if names is None:
            names = [row["tile"] for row in rows]
        elif names != [row["tile"] for row in rows]:
            raise SystemExit(f"{path.parent} lists other tiles than the first run.")
        counts.setdefault((run["model"], run["differences"]), []).append(
            np.array([[int(row[column]) for column in COUNTS] for row in rows]))
    if not counts:
        raise SystemExit(f"No {stem}.json files in {runs}. Run evaluate_unet.py or evaluate_terramind.py first.")
    order = sorted(counts, key=lambda key: (key[0] != "unet", key[0], list(CHANNELS).index(key[1])))
    return names, {key: np.stack(counts[key]) for key in order}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    add_evaluation_choice(parser)
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--top", type=int, default=5, help="Tiles to list for each comparison")
    parser.add_argument("--output", help="Table of all tiles to write (default: results/failures/tiles_<split>.csv)")
    args = parser.parse_args()

    stem, decision = chosen_evaluation(args)
    names, counts = load_tiles(args.runs, stem)
    labels = {key: f"{key[0]} + {key[1]}" for key in counts}
    events = np.array([event_of(name) for name in names])
    first = next(iter(counts.values()))[0]
    labelled = first[:, 0] + first[:, 2]
    flooded = labelled > 0
    largest = np.argsort(-labelled)
    covered = np.cumsum(labelled[largest]) / labelled.sum()

    print(f"Split: {args.split} | {decision} | runs per configuration:",
          {labels[key]: len(seeds) for key, seeds in counts.items()})
    print(f"{flooded.sum()} of {len(names)} tiles hold flooded-urban pixels, and the {np.searchsorted(covered, 0.5) + 1}"
          f" largest hold half of them.")

    print(f"\n{'Event':<24}{'Configuration':<24}{'Hits':>10}{'False alarms':>14}{'Misses':>10}"
          f"{'False alarms in tiles':>24}{'Flooded-urban tiles':>22}")
    print(f"{'':<82}{'without flooded urban':>24}{'without a hit':>22}")
    for event in (*sorted(set(events)), "All events"):
        inside = np.ones(len(names), dtype=bool) if event == "All events" else events == event
        for key, seeds in counts.items():
            hits, false_alarms, misses = seeds[:, inside].sum(axis=1).mean(axis=0)
            elsewhere = seeds[:, inside & ~flooded, 1].sum(axis=1).mean()
            unseen = (seeds[:, inside & flooded, 0] == 0).sum(axis=1).mean()
            print(f"{event:<24}{labels[key]:<24}{hits:10.0f}{false_alarms:14.0f}{misses:10.0f}"
                  f"{elsewhere / false_alarms if false_alarms else np.nan:24.1%}"
                  f"{f'{unseen:.0f} of {(inside & flooded).sum()}':>22}")

    print(f"\n{'Share found, by flooded-urban area in the tile':<50}" + "".join(f"{label:>24}" for label in labels.values()))
    for name, low, high in AREAS:
        inside = (labelled >= low) & (labelled < high)
        if not inside.any():
            continue
        print(f"{f'{name} ({inside.sum()} tiles)':<50}"
              + "".join(f"{seeds[:, inside, 0].sum(axis=1).mean() / labelled[inside].sum():24.2f}"
                        for seeds in counts.values()))

    mean = {key: seeds.mean(axis=0) for key, seeds in counts.items()}
    pairs = [((model, "none"), (model, differences)) for model, differences in counts
             if differences != "none" and (model, "none") in counts]
    pairs += [(("unet", "none"), (model, "none")) for model, differences in counts
              if model != "unet" and differences == "none" and ("unet", "none") in counts]
    pairs += [((f"{model}_random", "none"), (model, "none")) for model, differences in counts
              if differences == "none" and (f"{model}_random", "none") in counts]
    for before, after in pairs:
        change = mean[after][:, 1:].sum(axis=1) - mean[before][:, 1:].sum(axis=1)
        for title, order in ((f"fewer errors with {labels[after]} than with {labels[before]}", np.argsort(change)),
                             (f"more errors with {labels[after]} than with {labels[before]}", np.argsort(-change))):
            print(f"\nTiles with {title} (hits, false alarms, misses)")
            for index in order[:args.top]:
                print(f"  {names[index]:<36} labelled {labelled[index]:6d} | "
                      + " | ".join(f"{labels[key]} {' '.join(f'{value:6.0f}' for value in mean[key][index])}"
                                   for key in (before, after)))

    output = Path(args.output or f"results/failures/tiles_{stem}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["tile", "event", "labelled_FU"] + [f"{key[0]}_{key[1]}_{column}" for key in counts for column in COUNTS])
        for index, name in enumerate(names):
            writer.writerow([name, events[index], labelled[index]]
                            + [round(float(value), 1) for key in counts for value in mean[key][index]])
    print("\nWrote", output)


if __name__ == "__main__":
    main()
