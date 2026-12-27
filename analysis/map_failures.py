"""Map where each model misses or invents flooded urban across the test frames, one cell per tile, averaged over seeds."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from analysis.analyse_flood_differences import flood_name
from analysis.analyse_tiles import load_tiles
from analysis.bootstrap_results import table
from analysis.compare_with_paper import MODELS
from floodseg.data import CHANNELS, event_of
from floodseg.evaluation import add_evaluation_choice, chosen_evaluation

OUTPUT = Path("results/failures")
EMPTY = "#efefef"
RAMPS = {"in the labels": ["#c2c2c2", "#8a8a8a", "#474747"],
         "false alarms": ["#fbd3bd", "#f47230", "#a8410f", "#6b2706"],
         "misses": ["#b6d5f8", "#519ced", "#2370cd", "#0e3d7e"]}
TICKS = np.array([0, 1000, 2000, 5000, 10000, 20000, 50000])


def frames_of(names):
    positions = np.array([[int(number) for number in name.split("_ID_")[1].split("_")] for name in names])
    positions //= max(int(np.gcd.reduce(positions.ravel())), 1)
    frames = {}
    for index, name in enumerate(names):
        frames.setdefault(name.split("_ID_")[0], []).append(index)
    return {frame: (np.array(indices), positions[indices]) for frame, indices in sorted(frames.items())}


def frame_title(frame):
    event = event_of(frame)
    return flood_name(event) + ("" if frame == event else f", frame {frame.removeprefix(event + '_')}")


def plot(frames, rows, title, path):
    widths = [int(positions[:, 1].max()) + 1 for _, positions in frames.values()]
    height = max(int(positions[:, 0].max()) + 1 for _, positions in frames.values())
    norm = PowerNorm(0.5, vmin=0, vmax=max(values.max() for _, _, values in rows))
    colormaps = {group: LinearSegmentedColormap.from_list(group, [EMPTY] + ramp) for group, ramp in RAMPS.items()}
    side = 0.75 * 12 / (1.06 * sum(widths))
    figure = plt.figure(figsize=(12, 1.12 * side * height * len(rows) + 0.9))
    grid = figure.add_gridspec(len(rows), len(frames) + 1, width_ratios=widths + [0.03 * sum(widths)], left=0.15,
                               right=0.93, bottom=0.01, top=1 - 0.9 / figure.get_figheight(), wspace=0.04,
                               hspace=0.12)
    for row, (name, group, values) in enumerate(rows):
        for column, (frame, (indices, positions)) in enumerate(frames.items()):
            axis = figure.add_subplot(grid[row, column])
            image = np.full((height, widths[column]), np.nan)
            image[positions[:, 0], positions[:, 1]] = values[indices]
            axis.imshow(image, cmap=colormaps[group], norm=norm, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.text(0.01, 0.02, f"{values[indices].sum():,.0f}", transform=axis.transAxes, fontsize=8,
                      color="#666666", ha="left", va="bottom")
            if row == 0:
                axis.set_title(frame_title(frame), loc="left", fontsize=11, color="#191919")
            if column == 0:
                label = name.replace(", ", ",\n") + "\n" + group
                axis.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, color="#191919",
                                labelpad=10)
    for group, colormap in colormaps.items():
        spans = [row for row, (_, kind, _) in enumerate(rows) if kind == group]
        ticks = TICKS[TICKS <= norm.vmax]
        bar = figure.colorbar(ScalarMappable(norm, colormap), cax=figure.add_subplot(grid[spans[0]:spans[-1] + 1, -1]),
                              ticks=ticks)
        bar.outline.set_visible(False)
        bar.ax.set_yticklabels([f"{tick:,}" for tick in ticks])
        bar.ax.tick_params(labelsize=8, colors="#666666", length=0)
    figure.text(0.15, 1 - 0.2 / figure.get_figheight(), title, ha="left", va="top", fontsize=11, color="#191919")
    figure.text(0.15, 1 - 0.45 / figure.get_figheight(), "Bottom left of each map: its total. Square-root colour scale.",
                ha="left", va="top", fontsize=9, color="#666666")
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_choice(parser)
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--differences", choices=tuple(CHANNELS), default="none",
                        help="Map the runs that use these difference maps")
    parser.set_defaults(split="test")
    args = parser.parse_args()

    stem, decision = chosen_evaluation(args)
    names, counts = load_tiles(args.runs, stem)
    models = [model for model in MODELS if (model, args.differences) in counts]
    if not models:
        raise SystemExit(f"No runs with differences {args.differences} in {args.runs}.")
    mean = {model: counts[(model, args.differences)].mean(axis=0) for model in models}
    labels = mean[models[0]][:, 0] + mean[models[0]][:, 2]
    rows = [("Flooded urban", "in the labels", labels)]
    rows += [(MODELS[model], "false alarms", mean[model][:, 1]) for model in models]
    rows += [(MODELS[model], "misses", mean[model][:, 2]) for model in models]

    frames = frames_of(names)
    table(f"Flooded-urban pixels on the test frames, mean over seeds ({decision})",
          [frame_title(frame) for frame in frames] + ["All"],
          [(f"{name}, {group}", [f"{values[indices].sum():,.0f}" for indices, _ in frames.values()]
            + [f"{values.sum():,.0f}"]) for name, group, values in rows])
    print()
    for model in models:
        share = mean[model][labels == 0, 1].sum() / mean[model][:, 1].sum()
        print(f"{MODELS[model]}: {share:.0%} of the false alarms are in tiles without flooded urban in the labels")

    differences = "" if args.differences == "none" else f", runs with {args.differences} differences"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"map_{stem}{'' if args.differences == 'none' else '_' + args.differences}.png"
    plot(frames, rows, f"Flooded-urban pixels per 512 × 512 test tile, mean over seeds ({decision}{differences})",
         path)
    print("\nWrote", path)


if __name__ == "__main__":
    main()
