"""Compare the flooded-urban F1 on each test flood with the scores published with the UrbanSARFloods dataset."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis.analyse_flood_differences import flood_name
from analysis.analyse_tiles import load_tiles
from analysis.bootstrap_results import cell, resampled_f1, summary, table
from floodseg.evaluation import add_evaluation_choice, chosen_evaluation

OUTPUT = Path("results/paper")
MODELS = {"unet": "U-Net", "terramind_random": "TerraMind, random encoder", "terramind": "TerraMind"}
OURS = "#257de0"
PAPER = "#8a8a8a"


def published(path):
    scores = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            scores.setdefault(row["event"], {})[(row["model"], row["initialisation"])] = float(row["FU_F1"])
    return scores


def place(event):
    return event.split("_", 1)[1]


def best(scores):
    (model, initialisation), score = max(scores.items(), key=lambda item: item[1])
    return f"{score:.2f} ({model}, {initialisation})"


def plot(events, paper, ours, decision, path):
    labels = ["Paper, 18 runs"] + [f"Our {MODELS[model]}" for model in ours]
    positions = -np.arange(len(labels))
    figure, axes = plt.subplots(1, len(events), figsize=(12, 0.45 * len(labels) + 1.7), sharex=True, sharey=True,
                                constrained_layout=True)
    for column, (axis, event) in enumerate(zip(axes, events)):
        scores = paper[place(event)]
        axis.scatter(list(scores.values()), np.zeros(len(scores)), marker="|", s=90, color=PAPER, linewidths=1.5,
                     zorder=2)
        axis.scatter(scores[("Unet", "scratch")], 0, marker="D", s=42, color=PAPER, edgecolors="white",
                     linewidths=1.5, zorder=3)
        for position, (seeds, value, _, low, high) in zip(positions[1:], ours.values()):
            axis.plot([low[column], high[column]], [position, position], color=OURS, linewidth=2,
                      solid_capstyle="round", zorder=2)
            axis.scatter(seeds[:, column], np.full(len(seeds), position), marker="|", s=90, color=OURS,
                         linewidths=1.5, zorder=3)
            axis.scatter(value[column], position, s=55, color=OURS, edgecolors="white", linewidths=1.5, zorder=4)
        axis.set_title(flood_name(event), color="#191919", fontsize=11, loc="left")
        axis.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors="#666666", length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c2c2c2")
    right = max([max(scores.values()) for scores in paper.values()]
                + [max(np.nanmax(seeds), np.nanmax(high)) for seeds, _, _, _, high in ours.values()])
    axes[0].set_xlim(0, 1.05 * right)
    axes[0].set_xticks(np.arange(0, right, 0.1))
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels, color="#191919")
    axes[0].set_ylim(positions[-1] - 0.6, 0.6)
    figure.supxlabel(f"Flooded-urban F1 on the test flood (ours: {decision})", color="#666666", fontsize=10)
    handles = [Line2D([], [], color=PAPER, linestyle="none", marker="|", markersize=10, markeredgewidth=1.5,
                      label="Paper, one run"),
               Line2D([], [], color=PAPER, linestyle="none", marker="D", markersize=6, markeredgecolor="white",
                      label="Paper, U-Net from scratch"),
               Line2D([], [], color=OURS, linestyle="none", marker="|", markersize=10, markeredgewidth=1.5,
                      label="Ours, one seed"),
               Line2D([], [], color=OURS, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                      label="Ours, mean with 95% interval over test areas")]
    figure.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1), ncol=4, frameon=False, fontsize=10)
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_choice(parser)
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--published", default=OUTPUT / "published_scores.csv",
                        help="Scores from Tables 3 to 6 of the UrbanSARFloods paper, one line per model and test flood")
    parser.set_defaults(split="test")
    args = parser.parse_args()

    stem, decision = chosen_evaluation(args)
    names, counts = load_tiles(args.runs, stem)
    events, _, f1 = resampled_f1(names, counts)
    paper = published(args.published)
    ours = {model: (f1[(model, "none")][:, 0, :-1], *summary(f1, [(1, (model, "none"))]))
            for model in MODELS if (model, "none") in f1}

    rows = [("Paper, U-Net from scratch", [f"{paper[place(event)][('Unet', 'scratch')]:.2f}" for event in events]),
            ("Paper, U-Net with ImageNet encoder",
             [f"{paper[place(event)][('Unet', 'ImageNet')]:.2f}" for event in events]),
            ("Paper, best of its 18 runs", [best(paper[place(event)]) for event in events])]
    rows += [(f"Our {MODELS[model]}", [cell(*parts) for parts in list(zip(*result[1:]))[:-1]])
             for model, result in ours.items()]
    table(f"Flooded-urban F1 per test flood. Ours: {decision}, mean ± standard deviation over seeds [95% interval"
          " over resampled test areas]", [flood_name(event) for event in events], rows)

    path = OUTPUT / f"comparison_{stem}.png"
    plot(events, paper, ours, decision, path)
    print("\nWrote", path)


if __name__ == "__main__":
    main()
