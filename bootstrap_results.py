"""Confidence intervals for the flooded-urban F1, the gain from difference maps and the interaction, from resampled tiles."""

import argparse

import numpy as np

from analyse_tiles import event_of, load_tiles
from cutoff import add_evaluation_choice, chosen_evaluation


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
    labels = {key: f"{key[0]} + {key[1]}" for key in counts}
    frames = [name.split("_ID_")[0] for name in names]
    positions = np.array([[int(number) for number in name.split("_ID_")[1].split("_")] for name in names])
    side = args.block * max(int(np.gcd.reduce(positions.ravel())), 1)
    events = np.array([event_of(name) for name in names])
    blocks = np.array([f"{frame}_{row // side}_{col // side}" for frame, (row, col) in zip(frames, positions)])

    generator = np.random.default_rng(args.seed)
    weights = np.ones((args.samples + 1, len(names)))
    for event in sorted(set(events)):
        inside = np.flatnonzero(events == event)
        block_names, block_of_tile = np.unique(blocks[inside], return_inverse=True)
        draws = generator.multinomial(len(block_names), np.full(len(block_names), 1 / len(block_names)), args.samples)
        weights[1:, inside] = draws[:, block_of_tile]

    def event_mean_f1(seeds):
        per_event = []
        for event in sorted(set(events)):
            inside = events == event
            hits, false_alarms, misses = np.moveaxis(weights[:, inside] @ seeds[:, inside].astype(float), 2, 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                per_event.append(2 * hits / (2 * hits + false_alarms + misses))
        return np.nanmean(per_event, axis=0).mean(axis=0)

    f1 = {key: event_mean_f1(seeds) for key, seeds in counts.items()}
    rows = [(labels[key], f1[key], False) for key in counts]
    gains = {key: f1[key] - f1[(key[0], "none")] for key in counts if key[1] != "none" and (key[0], "none") in counts}
    rows += [(f"{labels[key]}, gain from the maps", gain, True) for key, gain in gains.items()]
    rows += [(f"{labels[key]}, ahead of unet + none", f1[key] - f1[("unet", "none")], True)
             for key in counts if key[0] != "unet" and key[1] == "none" and ("unet", "none") in counts]
    rows += [(f"{model} + none, ahead of {model}_random + none", f1[(model, "none")] - f1[(f"{model}_random", "none")],
              True) for model, differences in counts if differences == "none" and (f"{model}_random", "none") in counts]
    rows += [(f"Interaction for {key[1]}, {key[0]} gain - unet gain", gain - gains[("unet", key[1])], True)
             for key, gain in gains.items() if key[0] != "unet" and ("unet", key[1]) in gains]

    print(f"Split: {args.split} | {decision} | runs per configuration:",
          {labels[key]: len(seeds) for key, seeds in counts.items()})
    print(f"{args.samples} resamples of {len(set(blocks))} squares of {args.block} x {args.block} tiles, drawn within"
          f" each of the {len(set(events))} events. FU F1 is the mean over events and seeds.")
    print(f"\n{'':<56}{'Value':>8}{'95% interval':>20}{'Resamples above 0':>20}")
    for name, values, is_difference in rows:
        low, high = np.percentile(values[1:], [2.5, 97.5])
        above = f"{(values[1:] > 0).mean():.1%}" if is_difference else ""
        print(f"{name:<56}{values[0]:8.3f}{f'{low:.3f} to {high:.3f}':>20}{above:>20}")


if __name__ == "__main__":
    main()
