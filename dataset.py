from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

IGNORE_LABEL = 255
EMPTY_TILES = Path(__file__).with_name("empty_tiles.txt")


class UrbanSARFloods:
    def __init__(self, root, split):
        split_files = {
            "train": "Train_dataset.txt",
            "val": "Valid_dataset.txt",
        }
        if split not in split_files:
            raise ValueError("split must be 'train' or 'val'")

        self.root = Path(root)
        split_path = self.root / split_files[split]
        empty_tiles = set(EMPTY_TILES.read_text().split())
        self.mask_paths = [
            self.root / line.strip().removeprefix("../")
            for line in split_path.read_text().splitlines()
            if line.strip() and line.strip() not in empty_tiles
        ]

    def __len__(self):
        return len(self.mask_paths)

    def __getitem__(self, index):
        mask_path = self.mask_paths[index]
        tile_id = mask_path.name.removesuffix("_GT.tif")
        sar_path = mask_path.parent.parent / "SAR" / f"{tile_id}_SAR.tif"

        with rasterio.open(sar_path) as sar, rasterio.open(mask_path) as mask:
            aligned = (
                sar.shape == mask.shape
                and sar.crs == mask.crs
                and sar.transform.almost_equals(mask.transform)
            )
            if not aligned or sar.count != 8 or mask.count != 1:
                raise ValueError(f"Unexpected image or mask layout for {tile_id}")

            image = sar.read(out_dtype="float32", masked=True).filled(np.nan)
            labels = mask.read(1, masked=True)

        if np.ma.getmaskarray(labels).any() or not np.isin(labels.data, [0, 1, 2]).all():
            raise ValueError(f"Invalid labels in {mask_path}")
        missing = ~np.isfinite(image).all(axis=0)
        if missing.all():
            raise ValueError(f"No valid SAR pixels in {sar_path}")

        labels = labels.data.astype(np.int64)
        labels[missing] = IGNORE_LABEL
        return image, labels


class UrbanSARFloodsTest:
    def __init__(self, root, size=512):
        self.size = size
        self.windows = []
        self.names = []
        for mask_path in sorted(Path(root).glob("*/*_GT.tif")):
            sar_path = next(mask_path.parent.glob("*_SAR.tif"))
            with rasterio.open(sar_path) as sar, rasterio.open(mask_path) as mask:
                aligned = (
                    sar.shape == mask.shape
                    and sar.crs == mask.crs
                    and sar.transform.almost_equals(mask.transform)
                )
                if not aligned or sar.count != 8 or mask.count != 1:
                    raise ValueError(f"Unexpected image or mask layout for {mask_path.parent.name}")
                height, width = sar.shape
            for row in range(0, height, size):
                for col in range(0, width, size):
                    self.windows.append((sar_path, mask_path, row, col))
                    self.names.append(f"{mask_path.parent.name}_ID_{row // 256}_{col // 256}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        sar_path, mask_path, row, col = self.windows[index]
        window = Window(col, row, self.size, self.size)
        with rasterio.open(sar_path) as sar, rasterio.open(mask_path) as mask:
            image = sar.read(window=window, boundless=True, fill_value=np.nan, out_dtype="float32")
            labels = mask.read(1, window=window, boundless=True, fill_value=0)

        missing = ~np.isfinite(image).all(axis=0)
        if not np.isin(labels[~missing], [0, 1, 2]).all():
            raise ValueError(f"Invalid labels in {mask_path}, window at row {row}, column {col}")
        labels = np.nan_to_num(labels).astype(np.int64)
        labels[missing] = IGNORE_LABEL
        return image, labels