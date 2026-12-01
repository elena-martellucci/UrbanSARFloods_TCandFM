"""TerraMind Tiny segmentation model for experiments E2 and E4."""

import torch
from torch import nn
from torch.nn import functional as F
from terratorch import BACKBONE_REGISTRY


class TerraMindSegmentation(nn.Module):
    def __init__(self, use_differences=False):
        super().__init__()
        self.use_differences = use_differences

        # The same frozen encoder processes before and after images.
        self.encoder = BACKBONE_REGISTRY.build(
            "terramind_v1_tiny",
            pretrained=True,
            modalities=["S1GRD"],
        ).eval().requires_grad_(False)

        # The auxiliary branch receives coherence, optionally + differences.
        branch_channels = 6 if use_differences else 4
        self.auxiliary = nn.Sequential(
            nn.Conv2d(branch_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
        )

        # 192 before + 192 after + 64 auxiliary features.
        self.decoder = nn.Sequential(
            nn.Conv2d(448, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 1),
        )

    def encode(self, image):
        # The pretrained encoder is frozen.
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
        # Preserve evaluation mode for the frozen encoder.
        self.encoder.eval()

        before_features = self.encode(before)
        after_features = self.encode(after)

        auxiliary_features = self.auxiliary(auxiliary)
        auxiliary_features = F.interpolate(
            auxiliary_features,
            size=before_features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        features = torch.cat(
            [before_features, after_features, auxiliary_features],
            dim=1,
        )

        logits = self.decoder(features)
        return F.interpolate(
            logits,
            size=before.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
