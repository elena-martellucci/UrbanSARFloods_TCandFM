"""Plot the predictions of trained models on one tile, with the hits, false alarms and misses of both flood classes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from torch.utils.data import DataLoader

from choose_cutoff import load_run
from cutoff import chosen_cutoff, predict
from dataset import IGNORE_LABEL, UrbanSARFloods, UrbanSARFloodsTest
from temporal_features import CHANNEL_NAMES, POST_INTENSITY_VV, add_all_differences

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tile", help="Tile name as in val_tiles.csv or test_tiles.csv, for example 20230805_Hebei_1_ID_0_13")
parser.add_argument("--checkpoints", nargs="+", required=True,
                    help="One or more U-Net or TerraMind checkpoints to compare")
parser.add_argument("--cutoff", action="store_true",
                    help="Use the flooded-urban cut-off that choose_cutoff.py chose for each checkpoint")
parser.add_argument("--split", choices=("train", "val", "test"), default="test")
parser.add_argument("--data-root", help="Default: data/urban_sar_floods or, for test, data/urban_sar_floods_test")
parser.add_argument("--output", help="Image to write (default: results/failures/<tile>.png)")
args = parser.parse_args()

if args.split == "test":
    tiles = UrbanSARFloodsTest(args.data_root or "data/urban_sar_floods_test")
    names = tiles.names
else:
    tiles = UrbanSARFloods(args.data_root or "data/urban_sar_floods", args.split)
    names = [path.name.removesuffix("_GT.tif") for path in tiles.mask_paths]
if args.tile not in names:
    parser.error(f"{args.tile} is not a tile of the {args.split} split.")
image, labels = tiles[names.index(args.tile)]
missing = labels == IGNORE_LABEL
channels = add_all_differences(image)

class_names = ("Non-flooded", "Flooded open", "Flooded urban")
class_colours = ListedColormap(["#e1e0d9", "#2a78d6", "#eb6834"])
error_names = ("Neither", "Hit", "False alarm", "Miss")
error_colours = ListedColormap(["#e1e0d9", "#008a17", "#ee7fac", "#6a4ce2"])
class_colours.set_bad("white")
error_colours.set_bad("white")

figure, axes = plt.subplots(1 + len(args.checkpoints), 4, figsize=(14, 4.6 * (1 + len(args.checkpoints))),
                            constrained_layout=True, squeeze=False)
intensity = axes[0, 0].imshow(image[POST_INTENSITY_VV], cmap="gray", vmin=-25, vmax=0)
intensity_change = axes[0, 1].imshow(channels[CHANNEL_NAMES.index("intensity_difference_vv")], cmap="RdBu_r",
                                     vmin=-10, vmax=10)
coherence_drop = axes[0, 2].imshow(channels[CHANNEL_NAMES.index("coherence_difference_vv")], cmap="RdBu_r",
                                   vmin=-0.6, vmax=0.6)
truth = axes[0, 3].imshow(np.ma.masked_where(missing, labels), cmap=class_colours, vmin=-0.5, vmax=2.5,
                          interpolation="nearest")
figure.colorbar(intensity, ax=axes[0, 0], location="bottom", label="Post-event VV intensity (dB)")
figure.colorbar(intensity_change, ax=axes[0, 1], location="bottom", label="VV intensity change, post minus pre (dB)")
figure.colorbar(coherence_drop, ax=axes[0, 2], location="bottom", label="VV coherence drop, pre minus co")
figure.colorbar(truth, ax=axes[0, 3], location="bottom", ticks=[0, 1, 2]).ax.set_xticklabels(class_names)
axes[0, 3].set_title("Ground truth")
axes[0, 0].set_ylabel("Input", fontsize=12)

for row, checkpoint in enumerate(args.checkpoints, start=1):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    cutoff = chosen_cutoff(checkpoint, state) if args.cutoff else None
    model, windows = load_run(state, [(image, labels)], "cpu")
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(*inputs) for *inputs, _ in DataLoader(windows, batch_size=4)])
    per_side = int(len(logits) ** 0.5)
    logits = torch.cat([torch.cat(list(logits[start:start + per_side]), dim=2)
                        for start in range(0, len(logits), per_side)], dim=1)
    predictions = predict(logits.unsqueeze(0), cutoff)[0].numpy()
    title = f"{config['name']}, epoch {state['epoch']}, " + (f"cut-off {cutoff}" if args.cutoff else "highest class")

    predicted = axes[row, 0].imshow(np.ma.masked_where(missing, predictions), cmap=class_colours, vmin=-0.5,
                                    vmax=2.5, interpolation="nearest")
    figure.colorbar(predicted, ax=axes[row, 0], location="bottom", ticks=[0, 1, 2]).ax.set_xticklabels(class_names)
    axes[row, 0].set_title("Prediction")
    axes[row, 0].set_ylabel(title, fontsize=11)

    print(f"{title}:")
    for column, label in ((1, 2), (2, 1)):
        errors = np.zeros(labels.shape, dtype=np.int64)
        errors[(predictions == label) & (labels == label)] = 1
        errors[(predictions == label) & (labels != label)] = 2
        errors[(predictions != label) & (labels == label)] = 3
        errors = np.ma.masked_where(missing, errors)
        counts = [int((errors == code).sum()) for code in (1, 2, 3)]
        shown = axes[row, column].imshow(errors, cmap=error_colours, vmin=-0.5, vmax=3.5, interpolation="nearest")
        figure.colorbar(shown, ax=axes[row, column], location="bottom",
                        ticks=[0, 1, 2, 3]).ax.set_xticklabels(error_names)
        axes[row, column].set_title(f"{class_names[label]}\n{counts[0]} hits, {counts[1]} false alarms,"
                                    f" {counts[2]} misses", fontsize=10)
        print(f"  {class_names[label]}: {counts[0]} hits, {counts[1]} false alarms, {counts[2]} misses")
    axes[row, 3].axis("off")

for axis in axes.flat:
    axis.set_xticks([])
    axis.set_yticks([])

figure.suptitle(args.tile)
output = Path(args.output or f"results/failures/{args.tile}{'_cutoff' if args.cutoff else ''}.png")
output.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(output, dpi=100)
print("Saved", output)
