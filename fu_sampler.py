"""FU-aware weighted tile sampling for training only."""

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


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
