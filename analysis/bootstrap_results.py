"""Flooded-urban F1 per event and over events, with its spread over seeds and a 95% interval from resampled test areas."""

import argparse
import csv
from pathlib import Path

import numpy as np

from analysis.analyse_tiles import load_tiles
from floodseg.data import event_of
from floodseg.evaluation import add_evaluation_choice, chosen_evaluation

OUTPUT = Path("results/uncertainty")


def resampled_f1(names, counts, block=4, samples=2000, seed=0):
    frames = [name.split("_ID_")[0] for name in names]
    positions = np.array([[int(number) for number in name.split("_ID_")[1].split("_")] for name in names])
    side = block * max(int(np.gcd.reduce(positions.ravel())), 1)
    events = np.array([event_of(name) for name in names])
    blocks = np.array([f"{frame}_{row // side}_{col // side}" for frame, (row, col) in zip(frames, positions)])

    generator = np.random.default_rng(seed)
    weights = np.ones((samples + 1, len(names)))
    for event in sorted(set(events)):
        inside = np.flatnonzero(events == event)
        block_names, block_of_tile = np.unique(blocks[inside], return_inverse=True)
        draws = generator.multinomial(len(block_names), np.full(len(block_names), 1 / len(block_names)), samples)
        weights[1:, inside] = draws[:, block_of_tile]

    f1 = {}
    for key, seeds in counts.items():
        per_event = []
        for event in sorted(set(events)):
            inside = events == event
            hits, false_alarms, misses = np.moveaxis(weights[:, inside] @ seeds[:, inside].astype(float), 2, 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                per_event.append(2 * hits / (2 * hits + false_alarms + misses))
        per_event = np.stack(per_event, axis=2)
        f1[key] = np.concatenate([per_event, np.nanmean(per_event, axis=2, keepdims=True)], axis=2)
    return sorted(set(events)), len(set(blocks)), f1


def seed_variance(values):
    if len(values) < 2:
        return np.full(values.shape[1:], np.nan)
    return np.var(values, axis=0, ddof=1)


def summary(f1, terms):
    resampled = sum(weight * f1[key].mean(axis=0) for weight, key in terms)
    if len(terms) == 1:
        spread = np.sqrt(seed_variance(f1[terms[0][1]][:, 0]))
    else:
        spread = np.sqrt(sum(weight ** 2 * seed_variance(f1[key][:, 0]) / len(f1[key]) for weight, key in terms))
    low, high = np.nanpercentile(resampled[1:], [2.5, 97.5], axis=0)
    return resampled[0], spread, low, high


def comparisons(counts):
    gains = {key: (key[0], "none") for key in counts if key[1] != "none" and (key[0], "none") in counts}
    rows = [(f"{key[0]} + {key[1]}, gain from the maps", [(1, key), (-1, base)]) for key, base in gains.items()]
    rows += [(f"{key[0]} + none, ahead of unet + none", [(1, key), (-1, ("unet", "none"))])
             for key in counts if key[0] != "unet" and key[1] == "none" and ("unet", "none") in counts]
    rows += [(f"{model} + none, ahead of {model}_random + none",
              [(1, (model, "none")), (-1, (f"{model}_random", "none"))])
             for model, differences in counts if differences == "none" and (f"{model}_random", "none") in counts]
    rows += [(f"Interaction for {key[1]}, {key[0]} gain - unet gain",
              [(1, key), (-1, base), (-1, ("unet", key[1])), (1, ("unet", "none"))])
             for key, base in gains.items() if key[0] != "unet" and ("unet", key[1]) in gains]
    return rows


def cell(value, spread, low, high, sign=""):
    spread = f" ± {spread:.3f}" if np.isfinite(spread) else ""
    return f"{value:{sign}.3f}{spread} [{low:{sign}.2f}, {high:{sign}.2f}]"


def table(title, columns, rows):
    name_width = max(len(name) for name, _ in rows) + 2
    width = max([len(column) for column in columns] + [len(text) for _, cells in rows for text in cells]) + 2
    print(f"\n{title}")
    print(f"{'':<{name_width}}" + "".join(f"{column:>{width}}" for column in columns))
    for name, cells in rows:
        print(f"{name:<{name_width}}" + "".join(f"{text:>{width}}" for text in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    add_evaluation_choice(parser)
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--block", type=int, default=4,
                        help="Side, in tiles, of the squares that are resampled together (1 resamples single tiles)")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    stem, decision = chosen_evaluation(args)
    names, counts = load_tiles(args.runs, stem)
    events, squares, f1 = resampled_f1(names, counts, args.block, args.samples, args.seed)
    columns = events + ["Mean over events"]
    scores = [(f"{key[0]} + {key[1]}", summary(f1, [(1, key)])) for key in counts]
    differences = [(name, summary(f1, terms)) for name, terms in comparisons(counts)]

    print(f"Split: {args.split} | {decision} | runs per configuration:",
          {f"{key[0]} + {key[1]}": len(seeds) for key, seeds in counts.items()})
    print(f"{args.samples} resamples of {squares} squares of {args.block} x {args.block} tiles, drawn within each event.")
    table("Flooded-urban F1: mean ± standard deviation over seeds [95% interval over resampled test areas]", columns,
          [(name, [cell(*parts) for parts in zip(*result)]) for name, result in scores])
    table("Differences in flooded-urban F1: difference ± standard error over seeds [95% interval over resampled test"
          " areas]", columns, [(name, [cell(*parts, sign="+") for parts in zip(*result)]) for name, result in differences])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{stem}.csv"
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "quantity", "event", "value", "seed_spread", "low", "high"])
        for kind, rows in (("score", scores), ("difference", differences)):
            for name, result in rows:
                for index, column in enumerate(columns):
                    writer.writerow([kind, name, column] + [f"{part[index]:.4f}" for part in result])
    print("\nWrote", path)


if __name__ == "__main__":
    main()
