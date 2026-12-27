"""Count missing SAR pixels in both splits and list the tiles without any valid pixel."""

import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio

from floodseg.data import EMPTY_TILES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-root", default="data/urban_sar_floods")
parser.add_argument("--output", default=str(EMPTY_TILES), help="File to write the tiles without any valid pixel to")
parser.add_argument("--tiles-output", default="results/dataset/missing_pixels_per_tile.csv",
                    help="File to write the missing share of every tile to")
args = parser.parse_args()

root = Path(args.data_root)
names = ("Non-flooded", "Flooded open", "Flooded urban")
split_names = ("Training", "Validation")
empty_tiles = []
tiles = []

for split, list_name in zip(split_names, ("Train_dataset.txt", "Valid_dataset.txt")):
    lines = (root / list_name).read_text().split()
    tiles_with_missing = 0
    tiles_empty = 0
    pixels = np.zeros(3, dtype=np.int64)
    pixels_missing = np.zeros(3, dtype=np.int64)
    pixels_in_tiles_with_missing = np.zeros(3, dtype=np.int64)

    for line in lines:
        mask_path = root / line.removeprefix("../")
        sar_path = mask_path.parent.parent / "SAR" / mask_path.name.replace("_GT.tif", "_SAR.tif")
        with rasterio.open(sar_path) as sar, rasterio.open(mask_path) as mask:
            missing = ~np.isfinite(sar.read()).all(axis=0)
            labels = mask.read(1).astype(np.int64)

        counts = np.bincount(labels.ravel(), minlength=3)
        pixels += counts
        tiles.append((split, mask_path.parent.parent.name, mask_path.name.removesuffix("_GT.tif"), missing.mean()))
        if missing.any():
            tiles_with_missing += 1
            pixels_in_tiles_with_missing += counts
            pixels_missing += np.bincount(labels[missing], minlength=3)
        if missing.all():
            tiles_empty += 1
            empty_tiles.append(line)

    print(f"{split}: {len(lines)} tiles, {tiles_with_missing} with missing pixels"
          f" ({tiles_with_missing / len(lines):.1%}), {tiles_empty} without any valid pixel")
    print(f"Missing pixels: {pixels_missing.sum() / pixels.sum():.1%} of all pixels")
    print("Class               Pixels      Missing          In tiles with missing pixels")
    for name, total, gone, inside in zip(names, pixels, pixels_missing, pixels_in_tiles_with_missing):
        print(f"{name:<14} {total:11d} {gone:12d} {gone / total:6.1%} {inside:21d} {inside / total:6.1%}")
    print()

splits = np.array([tile[0] for tile in tiles])
folders = np.array([tile[1] for tile in tiles])
events = np.array([tile[2].split("_ID_")[0] for tile in tiles])
shares = np.array([tile[3] for tile in tiles])
bins = np.where(shares == 1, 11, np.ceil(shares * 10)).astype(int)
bin_names = ["None", "Up to 10%"] + [f"{low} to {low + 10}%" for low in range(10, 90, 10)] + ["90% to under 100%", "All"]


def tile_counts(selected):
    return "".join(f"{selected[splits == split].sum():10d} {selected[splits == split].mean():6.1%}"
                   for split in split_names)


def share_statistic(statistic, selected):
    return "".join(f"{statistic(shares[selected & (splits == split)]):17.1%}" for split in split_names)


def group_table(title, groups):
    print(f"{title:<28} {'Tiles':>6} {'With missing':>13} {'Mean missing':>13} {'More than 50%':>14}")
    for group in sorted(set(groups)):
        part = shares[groups == group]
        print(f"{group:<28} {len(part):6d} {(part > 0).sum():13d} {part.mean():13.1%} {(part > 0.5).sum():14d}")
    print()


print(f"{'Missing share of a tile':<40}" + "".join(f"{split:>17}" for split in split_names))
for index, name in enumerate(bin_names):
    print(f"{name:<40}" + tile_counts(bins == index))
print(f"{'More than 50%':<40}" + tile_counts(shares > 0.5))
print(f"{'More than 50%, with valid pixels':<40}" + tile_counts((shares > 0.5) & (shares < 1)))
print(f"{'Mean, all tiles':<40}" + share_statistic(np.mean, shares >= 0))
print(f"{'Mean, tiles with missing pixels':<40}" + share_statistic(np.mean, shares > 0))
print(f"{'Median, tiles with missing pixels':<40}" + share_statistic(np.median, shares > 0))
print()
group_table("Class folder, both splits", folders)
group_table("Flood event, both splits", events)

Path(args.output).write_text("".join(line + "\n" for line in empty_tiles))
print(f"Wrote {len(empty_tiles)} tiles without any valid pixel to {args.output}")
with open(args.tiles_output, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("split", "folder", "tile", "missing_share"))
    writer.writerows((split, folder, tile, f"{share:.6f}") for split, folder, tile, share in tiles)
print(f"Wrote the missing share of {len(tiles)} tiles to {args.tiles_output}")
