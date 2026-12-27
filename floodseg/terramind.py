"""TerraMind Tiny segmentation model for experiments E2 and E4, with its input channels, its datasets and FU-aware tile sampling for training."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
from terratorch import BACKBONE_REGISTRY

from floodseg.data import CHANNELS, prepare_input

ENCODER_WEIGHTS = ("pretrained", "random")

# Pretrained TerraMind S1GRD statistics (VV, VH order).
S1_MEAN = np.array([-12.599, -20.293], dtype=np.float32)[:, None, None]
S1_STD = np.array([5.195, 5.890], dtype=np.float32)[:, None, None]


class TerraMindSegmentation(nn.Module):
    def __init__(self, differences="none", encoder_weights="pretrained"):
        super().__init__()
        if encoder_weights not in ENCODER_WEIGHTS:
            raise ValueError(f"Unknown encoder weights: {encoder_weights}")
        self.differences = differences

        # Shared encoder, pretrained or random, frozen for both time points.
        self.encoder = BACKBONE_REGISTRY.build(
            "terramind_v1_tiny",
            pretrained=encoder_weights == "pretrained",
            modalities=["S1GRD"],
        ).eval().requires_grad_(False)

        # Compress pretrained features before upsampling.
        self.before_projection = nn.Conv2d(192, 32, 1)
        self.after_projection = nn.Conv2d(192, 32, 1)

        # Preserve full-resolution coherence / difference features.
        difference_maps = len(CHANNELS[differences]) - len(CHANNELS["none"])
        branch_channels = 4 + difference_maps
        self.auxiliary = nn.Sequential(
            nn.Conv2d(branch_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
        )

        # 32 before + 32 after + 64 auxiliary channels.
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 1),
        )

    def encode(self, image):
        with torch.no_grad():
            tokens = self.encoder({"S1GRD": image})[-1]

        batch, num_tokens, channels = tokens.shape
        grid_size = int(num_tokens ** 0.5)

        if grid_size * grid_size != num_tokens:
            raise ValueError("Expected a square token grid.")

        return tokens.transpose(1, 2).reshape(
            batch, channels, grid_size, grid_size
        )

    def forward(self, before, after, auxiliary):
        self.encoder.eval()

        before_features = self.before_projection(
            self.encode(before)
        )
        after_features = self.after_projection(
            self.encode(after)
        )

        # Upsample compact TerraMind features to full resolution.
        target_size = auxiliary.shape[-2:]

        before_features = F.interpolate(
            before_features,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        after_features = F.interpolate(
            after_features,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        # Unlike the original model, do not downsample this branch.
        auxiliary_features = self.auxiliary(auxiliary)

        features = torch.cat(
            [before_features, after_features, auxiliary_features],
            dim=1,
        )

        return self.decoder(features)


def build_terramind(config):
    return TerraMindSegmentation(
        differences=config["differences"],
        encoder_weights=config.get("encoder_weights", "pretrained"),
    )


def terramind_label(config):
    weights = config.get("encoder_weights", "pretrained")
    return "terramind" if weights == "pretrained" else f"terramind_{weights}"


def prepare_terramind_inputs(image, differences="none"):
    """Return pre-intensity, post-intensity, and auxiliary inputs."""
    if image.shape[0] != 8:
        raise ValueError(f"Expected eight radar bands, got {image.shape}")

    # Dataset uses VH, VV; TerraMind expects VV, VH.
    before = image[[5, 4]]
    after = image[[7, 6]]

    # Normalize pretrained-encoder inputs separately.
    before = (before - S1_MEAN) / S1_STD
    after = (after - S1_MEAN) / S1_STD

    # Reuse Beyza's training-set normalization for auxiliary inputs.
    prepared = prepare_input(image, differences)
    coherence_bands, difference_maps = prepared[:4], prepared[8:]
    auxiliary = np.concatenate([coherence_bands, difference_maps])

    # Fill remaining missing inputs after normalization.
    before = np.nan_to_num(before, nan=0.0)
    after = np.nan_to_num(after, nan=0.0)

    return (
        np.ascontiguousarray(before, dtype=np.float32),
        np.ascontiguousarray(after, dtype=np.float32),
        np.ascontiguousarray(auxiliary, dtype=np.float32),
    )


class PreparedTerraMindTiles(Dataset):
    def __init__(self, tiles, differences="none", crop_size=None):
        self.tiles = tiles
        self.differences = differences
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
            image, differences=self.differences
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


class ValidationWindows(Dataset):
    """Evaluate every pixel using non-overlapping 256x256 windows."""

    def __init__(self, tiles, differences, window_size=256):
        self.tiles = tiles
        self.differences = differences
        self.window_size = window_size

        # UrbanSARFloods tiles are 512x512.
        if 512 % window_size != 0:
            raise ValueError("Window size must divide 512.")

        self.windows_per_side = 512 // window_size
        self.windows_per_tile = self.windows_per_side ** 2

    def __len__(self):
        return len(self.tiles) * self.windows_per_tile

    def __getitem__(self, index):
        tile_index = index // self.windows_per_tile
        window_index = index % self.windows_per_tile

        image, labels = self.tiles[tile_index]
        size = self.window_size

        row = (window_index // self.windows_per_side) * size
        col = (window_index % self.windows_per_side) * size

        image = image[:, row:row + size, col:col + size]
        labels = labels[row:row + size, col:col + size]

        before, after, auxiliary = prepare_terramind_inputs(
            image, differences=self.differences
        )

        return (
            torch.from_numpy(before),
            torch.from_numpy(after),
            torch.from_numpy(auxiliary),
            torch.from_numpy(np.ascontiguousarray(labels)),
        )


def build_fu_sampler(dataset_size, fu_indices_path, seed=0, fu_fraction=0.5):
    """Sample FU-containing and other tiles with chosen probabilities."""

    fu_indices = np.load(fu_indices_path)

    if not 0 < fu_fraction < 1:
        raise ValueError("fu_fraction must be between 0 and 1")

    if len(fu_indices) == 0:
        raise ValueError("No FU-containing tiles found")

    if np.any(fu_indices < 0) or np.any(fu_indices >= dataset_size):
        raise ValueError("FU indices do not match the dataset")

    if len(np.unique(fu_indices)) != len(fu_indices):
        raise ValueError("Duplicate FU indices found")

    fu_count = len(fu_indices)
    other_count = dataset_size - fu_count

    if other_count == 0:
        raise ValueError("No non-FU tiles found")

    # Distribute probability mass across the two tile groups.
    weights = torch.full(
        (dataset_size,),
        (1 - fu_fraction) / other_count,
        dtype=torch.double,
    )

    weights[torch.as_tensor(fu_indices, dtype=torch.long)] = (
        fu_fraction / fu_count
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=dataset_size,
        replacement=True,
        generator=generator,
    )
