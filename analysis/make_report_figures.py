"""Draw the figures of the report in report/figures and print its result tables as LaTeX rows."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from analysis.analyse_flood_differences import flood_name
from analysis.analyse_tiles import load_tiles
from analysis.bootstrap_results import resampled_f1, summary
from analysis.compare_with_paper import place, published
from analysis.map_failures import EMPTY, RAMPS, frames_of
from floodseg.evaluation import scores

RUNS = Path("results/runs")
OUTPUT = Path("report/figures")
MODELS = {"unet": "U-Net", "terramind_random": "TerraMind, random encoder", "terramind": "TerraMind"}
INPUTS = {"none": "original bands", "intensity": "+ intensity differences", "coherence": "+ coherence differences"}
RULES = ("test", "test_last", "test_cutoff")
CONTRASTS = {"terramind + none, ahead of unet + none": "TerraMind $-$ U-Net",
             "terramind_random + none, ahead of unet + none": "TerraMind, random encoder $-$ U-Net",
             "terramind + none, ahead of terramind_random + none": "TerraMind $-$ TerraMind, random encoder",
             "unet + intensity, gain from the maps": "Intensity differences, U-Net",
             "terramind + intensity, gain from the maps": "Intensity differences, TerraMind",
             "Interaction for intensity, terramind gain - unet gain": "Interaction, intensity",
             "unet + coherence, gain from the maps": "Coherence differences, U-Net",
             "terramind + coherence, gain from the maps": "Coherence differences, TerraMind",
             "Interaction for coherence, terramind gain - unet gain": "Interaction, coherence"}
FRAME = "20230609_NovaKakhovka"
OURS = "#2370cd"
PAPER = "#8a8a8a"
TEXT = "#191919"
MUTED = "#666666"
WIDTH = 7.0

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "axes.titlesize": 7.5,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT})


def event_means(stem, metric):
    values = {}
    for path in sorted(RUNS.glob(f"*/{stem}.json")):
        run = json.loads(path.read_text())
        per_event = [scores(confusion)[metric] for confusion in run["confusion"].values()]
        values.setdefault((run["model"], run["differences"]), []).append(np.nanmean(per_event))
    return {key: np.array(numbers) for key, numbers in values.items()}


def mean_and_spread(values):
    return f"{values.mean():.3f} $\\pm$ {values.std(ddof=1):.3f}"


def score_rows():
    fu = {stem: event_means(stem, "FU_f1") for stem in RULES}
    fo = event_means("test", "FO_f1")
    print("\n% Table: flooded-urban F1 under the three rules and flooded-open F1, mean over floods")
    for model, name in MODELS.items():
        for differences, label in INPUTS.items():
            key = (model, differences)
            if key in fu["test"]:
                cells = [mean_and_spread(fu[stem][key]) for stem in RULES] + [mean_and_spread(fo[key])]
                print(f"{name} & {label} & " + " & ".join(cells) + " \\\\")


def signed(number, digits):
    text = f"{number:+.{digits}f}"
    text = text[1:] if float(text) == 0 else text
    return text.replace("-", "$-$").replace("+", "$+$")


def contrast_rows():
    rows = {}
    for stem in ("test", "test_cutoff"):
        with open(Path("results/uncertainty") / f"{stem}.csv", newline="") as file:
            for row in csv.DictReader(file):
                if row["kind"] == "difference" and row["event"] == "Mean over events" and row["quantity"] in CONTRASTS:
                    value, spread, low, high = (float(row[column]) for column in ("value", "seed_spread", "low", "high"))
                    rows.setdefault(row["quantity"], []).append(
                        f"{signed(value, 3)} $\\pm$ {spread:.3f} & [{signed(low, 2)}, {signed(high, 2)}]")
    print("\n% Table: differences in flooded-urban F1, mean over floods, both rules")
    for quantity, name in CONTRASTS.items():
        if len(rows.get(quantity, [])) == 2:
            print(f"{name} & " + " & ".join(rows[quantity]) + " \\\\")


def style(axis):
    axis.grid(axis="x", color="#e7e7e7", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=2)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#c2c2c2")


def comparison_figure(path):
    names, counts = load_tiles(RUNS, "test")
    events, _, f1 = resampled_f1(names, counts)
    paper = published(Path("results/paper/published_scores.csv"))
    ours = {model: (f1[(model, "none")][:, 0, :-1], *summary(f1, [(1, (model, "none"))]))
            for model in MODELS if (model, "none") in f1}
    labels = ["Paper, 18 runs"] + [f"Our {name}" for model, name in MODELS.items() if model in ours]
    positions = -np.arange(len(labels))
    figure, axes = plt.subplots(1, len(events), figsize=(WIDTH, 0.22 * len(labels) + 0.7), sharex=True,
                                sharey=True, constrained_layout=True)
    for column, (axis, event) in enumerate(zip(axes, events)):
        published_scores = paper[place(event)]
        axis.scatter(list(published_scores.values()), np.zeros(len(published_scores)), marker="|", s=40,
                     color=PAPER, linewidths=1, zorder=2)
        axis.scatter(published_scores[("Unet", "scratch")], 0, marker="D", s=18, color=PAPER, edgecolors="white",
                     linewidths=0.8, zorder=3)
        for position, (seeds, value, _, low, high) in zip(positions[1:], ours.values()):
            axis.plot([low[column], high[column]], [position, position], color=OURS, linewidth=1.3,
                      solid_capstyle="round", zorder=2)
            axis.scatter(seeds[:, column], np.full(len(seeds), position), marker="|", s=40, color=OURS,
                         linewidths=1, zorder=3)
            axis.scatter(value[column], position, s=22, color=OURS, edgecolors="white", linewidths=0.8, zorder=4)
        axis.set_title(flood_name(event), color=TEXT, loc="left", pad=3)
        style(axis)
    axes[0].set_xlim(0, 0.6)
    axes[0].set_xticks(np.arange(0, 0.61, 0.1))
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels)
    axes[0].set_ylim(positions[-1] - 0.6, 0.6)
    figure.supxlabel("Flooded-urban F1 on the test flood (ours: best epoch, highest class)", color=MUTED,
                     fontsize=7)
    handles = [Line2D([], [], color=PAPER, linestyle="none", marker="|", markersize=6, markeredgewidth=1,
                      label="paper, one run"),
               Line2D([], [], color=PAPER, linestyle="none", marker="D", markersize=4, markeredgecolor="white",
                      label="paper, U-Net from scratch"),
               Line2D([], [], color=OURS, linestyle="none", marker="|", markersize=6, markeredgewidth=1,
                      label="ours, one seed"),
               Line2D([], [], color=OURS, linewidth=1.3, marker="o", markersize=4.5, markeredgecolor="white",
                      label="ours, mean over seeds with 95% interval over test areas")]
    figure.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1), ncol=4, frameon=False, fontsize=7,
                  handletextpad=0.4, columnspacing=1.2)
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)


def failure_figure(stem, path):
    names, counts = load_tiles(RUNS, stem)
    models = [model for model in MODELS if (model, "none") in counts]
    mean = {model: counts[(model, "none")].mean(axis=0) for model in models}
    indices, positions = frames_of(names)[FRAME]
    height, width = positions.max(axis=0) + 1
    labels = (mean[models[0]][:, 0] + mean[models[0]][:, 2])[indices]

    def image(values):
        grid = np.full((height, width), np.nan)
        grid[positions[:, 0], positions[:, 1]] = values
        return grid

    panels = [("FU pixels in the labels", "in the labels", labels)] + [
        (MODELS[model], "false alarms", mean[model][indices, 1]) for model in models]
    norm = PowerNorm(0.5, vmin=0, vmax=max(values.max() for _, _, values in panels))
    colormaps = {group: LinearSegmentedColormap.from_list(group, [EMPTY] + ramp) for group, ramp in RAMPS.items()}
    panel_width = WIDTH / len(panels)
    figure, axes = plt.subplots(1, len(panels), figsize=(WIDTH, panel_width * height / width + 0.6),
                                gridspec_kw={"wspace": 0.04})
    labelled = np.argwhere(image(labels) > 0)
    for column, (axis, (name, group, values)) in enumerate(zip(axes, panels)):
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.imshow(image(values), cmap=colormaps[group], norm=norm, interpolation="nearest")
        if column:
            for y, x in labelled:
                axis.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="#8a8a8a",
                                         linewidth=0.3))
        axis.text(0.01, 0.03, f"{values.sum():,.0f}", transform=axis.transAxes, fontsize=6.5, color=MUTED,
                  ha="left", va="bottom")
        axis.set_title(name, color=TEXT, loc="left", pad=3)
    ticks = [tick for tick in (0, 1000, 4000, 10000) if tick <= norm.vmax]
    for axis, group, title in ((axes[0], "in the labels", "FU pixels per tile"),
                               (axes[1], "false alarms", "FU false alarms per tile")):
        bar_axis = axis.inset_axes([0, -0.13, 0.9, 0.06])
        bar = figure.colorbar(ScalarMappable(norm, colormaps[group]), cax=bar_axis, orientation="horizontal",
                              ticks=ticks)
        bar.outline.set_visible(False)
        bar.ax.set_xticklabels([f"{tick // 1000}k" if tick else "0" for tick in ticks])
        bar.ax.tick_params(labelsize=6, colors=MUTED, length=0, pad=1)
        bar.ax.set_xlabel(title, fontsize=6.5, color=TEXT, labelpad=1)
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison_figure(OUTPUT / "paper_comparison.pdf")
    failure_figure("test", OUTPUT / "failures_nova_kakhovka.pdf")
    score_rows()
    contrast_rows()
    print("\nWrote", ", ".join(str(path) for path in sorted(OUTPUT.glob("*.pdf"))))


if __name__ == "__main__":
    main()
