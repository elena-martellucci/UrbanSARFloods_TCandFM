"""Dataset preparation for TerraMind E2 and E4."""

import numpy as np
import torch
from torch.utils.data import Dataset

from terramind_inputs import prepare_terramind_inputs


class PreparedTerraMindTiles(Dataset):
    def __init__(self, tiles, use_differences=False, crop_size=None):
        self.tiles = tiles
        self.use_differences = use_differences
        self.crop_size = crop_size

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        image, labels = self.tiles[index]

        # Match U-Net's random training crop.
        size = self.crop_size
        if size:
            row = torch.randint(labels.shape[0] - size + 1, ()).item()
            col = torch.randint(labels.shape[1] - size + 1, ()).item()

            image = image[:, row:row + size, col:col + size]
            labels = labels[row:row + size, col:col + size]

        # Produce the three inputs for TerraMind.
        before, after, auxiliary = prepare_terramind_inputs(
            image, use_differences=self.use_differences
        )

        before = torch.from_numpy(before)
        after = torch.from_numpy(after)
        auxiliary = torch.from_numpy(auxiliary)
        labels = torch.from_numpy(np.ascontiguousarray(labels))

        if size:
            # Apply identical augmentation to all inputs and mask.
            turns = torch.randint(4, ()).item()

            before = torch.rot90(before, turns, dims=(1, 2))
            after = torch.rot90(after, turns, dims=(1, 2))
            auxiliary = torch.rot90(auxiliary, turns, dims=(1, 2))
            labels = torch.rot90(labels, turns, dims=(0, 1))

            if torch.rand(()).item() < 0.5:
                before = before.flip(2)
                after = after.flip(2)
                auxiliary = auxiliary.flip(2)
                labels = labels.flip(1)

        return before, after, auxiliary, labels
