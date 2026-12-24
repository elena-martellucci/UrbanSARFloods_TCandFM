"""Compare the difference maps of flooded-urban, flooded-open and non-flooded pixels, flood by flood."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.lines import Line2D
from rasterio.windows import Window

from analyse_tiles import event_of
from dataset import UrbanSARFloods, UrbanSARFloodsTest
from temporal_features import CHANNEL_NAMES, DIFFERENCE_VV, add_all_differences

MAPS = CHANNEL_NAMES[DIFFERENCE_VV:]
TITLES = ("VV intensity change (dB)", "VH intensity change (dB)", "VV coherence drop", "VH coherence drop")
CLASSES = ("NF", "FO", "FU")
OUTPUT = Path("results/temporal")


def flooded_urban_tiles(split, root):
    if split == "test":
        tiles = UrbanSARFloodsTest(root or "data/urban_sar_floods_test")
        for index, (_, mask_path, row, col) in enumerate(tiles.windows):
            with rasterio.open(mask_path) as mask:
                labels = mask.read(1, window=Window(col, row, tiles.size, tiles.size), boundless=True, fill_value=0)
            if (labels == 2).any():
                yield tiles.names[index], *tiles[index]
        return
    for name in ("train", "val"):
        tiles = UrbanSARFloods(root or "data/urban_sar_floods", name)
        for index, path in enumerate(tiles.mask_paths):
            if path.parent.parent.name == "03_FU":
                yield path.name.removesuffix("_GT.tif"), *tiles[index]


def class_statistics(tiles):
    statistics = {}
    count = 0
    for name, image, labels in tiles:
        maps = add_all_differences(image)[DIFFERENCE_VV:].astype(np.float64)
        pixels, sums, squares = statistics.setdefault(event_of(name), (np.zeros(3), np.zeros((3, 4)), np.zeros((3, 4))))
        for label in range(3):
            values = maps[:, labels == label]
            pixels[label] += values.shape[1]
            sums[label] += values.sum(axis=1)
            squares[label] += np.square(values).sum(axis=1)
        count += 1
    return statistics, count


def write_statistics(path, split, statistics):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "event", "class", "pixels"] + [f"{name}_{value}" for name in MAPS for value in ("mean", "std")])
        for event in sorted(statistics):
            pixels, sums, squares = statistics[event]
            for label, class_name in enumerate(CLASSES):
                if pixels[label]:
                    mean = sums[label] / pixels[label]
                    std = np.sqrt(np.maximum(squares[label] / pixels[label] - mean ** 2, 0))
                    writer.writerow([split, event, class_name, int(pixels[label])]
                                    + [f"{value:.5f}" for pair in zip(mean, std) for value in pair])


def read_statistics(paths):
    table = {}
    for path in paths:
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                mean, std = (np.array([float(row[f"{name}_{value}"]) for name in MAPS]) for value in ("mean", "std"))
                table.setdefault((row["split"], row["event"]), {})[row["class"]] = (int(row["pixels"]), mean, std)
    return table


def gaps(classes, label, min_pixels):
    if label not in classes or "NF" not in classes or classes[label][0] < min_pixels:
        return None
    (pixels, mean, std), (background, background_mean, background_std) = classes[label], classes["NF"]
    pooled = np.sqrt((pixels * std ** 2 + background * background_std ** 2) / (pixels + background))
    return mean - background_mean, (mean - background_mean) / pooled


def flood_name(event):
    date, place = event.split("_", 1)
    return f"{re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', place).replace('_', ' ')} {date[:4]}"


def print_gaps(table, split, min_pixels, count):
    floods = [key for key in sorted(table) if key[0] == split]
    print(f"{split}: {count} tiles that hold flooded urban, from {len(floods)} floods")
    print("\nFlooded urban minus non-flooded in these tiles: difference of the means, and in brackets in pooled"
          " standard deviations")
    print(f"{'Flood':<24}{'FU pixels':>11}" + "".join(f"{title:>26}" for title in TITLES))
    for key in floods:
        result = gaps(table[key], "FU", min_pixels)
        cells = [f"{gap:+.2f} ({standardised:+.2f})" for gap, standardised in zip(*result)] if result else ["-"] * 4
        print(f"{flood_name(key[1]):<24}{table[key]['FU'][0]:>11,}" + "".join(f"{cell:>26}" for cell in cells))
    for label, name in (("FU", "Flooded urban"), ("FO", "Flooded open")):
        results = [result for result in (gaps(table[key], label, min_pixels) for key in floods) if result]
        print(f"\n{name} against non-flooded, in the {len(results)} floods with at least {min_pixels:,} such pixels:")
        for index, title in enumerate(TITLES):
            standardised = np.array([result[1][index] for result in results])
            print(f"  {title:<26} higher in {(standardised > 0).sum():>2}, lower in {(standardised < 0).sum():>2},"
                  f" from {standardised.min():+.2f} to {standardised.max():+.2f} standard deviations")


def plot(table, min_pixels, path):
    floods = [key for key in sorted(table, key=lambda key: (key[0] == "test", key[1]))
              if gaps(table[key], "FU", min_pixels)]
    positions = []
    for index, key in enumerate(floods):
        step = 1.8 if index and key[0] != floods[index - 1][0] else 1
        positions.append(positions[-1] - step if positions else 0)
    figure, axes = plt.subplots(1, len(MAPS), figsize=(13, 0.32 * len(floods) + 1.6), sharex=True, sharey=True,
                                constrained_layout=True)
    for index, (axis, title) in enumerate(zip(axes, TITLES)):
        axis.axvline(0, color="#666666", linewidth=1, zorder=1)
        for position, key in zip(positions, floods):
            urban = gaps(table[key], "FU", min_pixels)[1][index]
            axis.plot([0, urban], [position, position], color="#257de0", linewidth=2, solid_capstyle="round", zorder=2)
            axis.scatter(urban, position, s=50, color="#257de0", edgecolors="white", linewidths=1.5, zorder=4)
            open_area = gaps(table[key], "FO", min_pixels)
            if open_area:
                axis.scatter(open_area[1][index], position, s=38, marker="D", color="#8a8a8a", edgecolors="white",
                             linewidths=1.5, zorder=3)
        axis.set_title(title.removesuffix(" (dB)"), color="#191919", fontsize=11, loc="left")
        axis.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors="#666666", length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c2c2c2")
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([flood_name(event) + (" (test)" if split == "test" else "") for split, event in floods],
                            color="#191919")
    figure.supxlabel("Class mean minus the non-flooded mean in the same tiles, in pooled standard deviations",
                     color="#666666", fontsize=10)
    handles = [Line2D([], [], color="#257de0", linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                      label="Flooded urban"),
               Line2D([], [], color="#8a8a8a", linestyle="none", marker="D", markersize=6, markeredgecolor="white",
                      label="Flooded open")]
    figure.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=10)
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("trainval", "test"), default="trainval",
                        help="trainval reads the flooded-urban tiles of both lists, test the windows of the test frames")
    parser.add_argument("--data-root", help="Default: data/urban_sar_floods or, for test, data/urban_sar_floods_test")
    parser.add_argument("--min-pixels", type=int, default=1000,
                        help="Leave out a class in a flood that has fewer pixels than this")
    args = parser.parse_args()

    statistics, count = class_statistics(flooded_urban_tiles(args.split, args.data_root))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"flood_differences_{args.split}.csv"
    write_statistics(path, args.split, statistics)
    table = read_statistics(sorted(OUTPUT.glob("flood_differences_*.csv")))
    print_gaps(table, args.split, args.min_pixels, count)
    plot(table, args.min_pixels, OUTPUT / "flood_differences.png")
    print("\nWrote", path, "and", OUTPUT / "flood_differences.png")


if __name__ == "__main__":
    main()
