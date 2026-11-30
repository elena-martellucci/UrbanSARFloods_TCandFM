"""Compute the mean and standard deviation of every input channel and the class pixel counts on the training split."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import IGNORE_LABEL, UrbanSARFloods
from temporal_features import CHANNEL_NAMES, NORMALISATION, add_all_differences

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-root", default="data/urban_sar_floods")
parser.add_argument("--output", default=str(NORMALISATION))
args = parser.parse_args()

dataset = UrbanSARFloods(args.data_root, "train")
sums = np.zeros(len(CHANNEL_NAMES))
squared_sums = np.zeros(len(CHANNEL_NAMES))
class_pixels = np.zeros(3, dtype=np.int64)

for index in range(len(dataset)):
    image, labels = dataset[index]
    valid = labels != IGNORE_LABEL
    pixels = add_all_differences(image)[:, valid].astype(np.float64)
    sums += pixels.sum(axis=1)
    squared_sums += (pixels ** 2).sum(axis=1)
    class_pixels += np.bincount(labels[valid], minlength=3)
    if (index + 1) % 500 == 0:
        print(f"{index + 1} of {len(dataset)} tiles", flush=True)

count = class_pixels.sum()
mean = sums / count
std = np.sqrt(squared_sums / count - mean ** 2)

Path(args.output).write_text(json.dumps({
    "channels": CHANNEL_NAMES,
    "mean": mean.round(6).tolist(),
    "std": std.round(6).tolist(),
    "class_pixels": class_pixels.tolist(),
}, indent=2) + "\n")

print(f"Training tiles: {len(dataset)}, valid pixels: {count}")
print("Class pixels [non-flooded, flooded open, flooded urban]:", class_pixels.tolist())
print("Channel                         Mean      Std")
for name, channel_mean, channel_std in zip(CHANNEL_NAMES, mean, std):
    print(f"{name:<26} {channel_mean:9.4f} {channel_std:8.4f}")
print("Wrote", args.output)
