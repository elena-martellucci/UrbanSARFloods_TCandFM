"""Generate indices of training tiles containing flooded-urban pixels."""

import argparse
from pathlib import Path

import numpy as np
import rasterio

from floodseg.data import UrbanSARFloods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/urban_sar_floods")
    parser.add_argument("--output", default="data/fu_train_indices.npy")
    args = parser.parse_args()

    dataset = UrbanSARFloods(args.data_root, split="train")
    fu_indices = []

    for index, mask_path in enumerate(dataset.mask_paths):
        with rasterio.open(mask_path) as mask:
            labels = mask.read(1)

        if np.any(labels == 2):
            fu_indices.append(index)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    np.save(output, np.asarray(fu_indices, dtype=np.int64))

    print(f"Training tiles: {len(dataset)}")
    print(f"Tiles containing FU: {len(fu_indices)}")
    print(f"Saved FU indices to: {output}")


if __name__ == "__main__":
    main()
