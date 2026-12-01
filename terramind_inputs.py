"""Prepare UrbanSARFloods input channels for TerraMind E2 and E4."""

import numpy as np

from temporal_features import prepare_input

# Pretrained TerraMind S1GRD statistics (VV, VH order).
S1_MEAN = np.array([-12.599, -20.293], dtype=np.float32)[:, None, None]
S1_STD = np.array([5.195, 5.890], dtype=np.float32)[:, None, None]


def prepare_terramind_inputs(image, use_differences=False):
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
    mode = "intensity" if use_differences else "none"
    prepared = prepare_input(image, mode)
    indices = [0, 1, 2, 3, 8, 9] if use_differences else [0, 1, 2, 3]
    auxiliary = prepared[indices]

    # Fill remaining missing inputs after normalization.
    before = np.nan_to_num(before, nan=0.0)
    after = np.nan_to_num(after, nan=0.0)

    return (
        np.ascontiguousarray(before, dtype=np.float32),
        np.ascontiguousarray(after, dtype=np.float32),
        np.ascontiguousarray(auxiliary, dtype=np.float32),
    )
  