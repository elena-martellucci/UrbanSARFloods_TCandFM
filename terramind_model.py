"""TerraMind Tiny segmentation model for experiments E2 and E4."""

import torch
from torch import nn
from torch.nn import functional as F
from terratorch import BACKBONE_REGISTRY

from temporal_features import CHANNELS


class TerraMindSegmentation(nn.Module):
    def __init__(self, differences="none"):
        super().__init__()
        self.differences = differences

        # Shared pretrained encoder, frozen for both time points.
        self.encoder = BACKBONE_REGISTRY.build(
            "terramind_v1_tiny",
            pretrained=True,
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
