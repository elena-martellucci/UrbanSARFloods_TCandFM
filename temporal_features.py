"""Explicit temporal-change features for UrbanSARFloods tiles."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PRE_COHERENCE_VH = 0
PRE_COHERENCE_VV = 1
CO_COHERENCE_VH = 2
CO_COHERENCE_VV = 3
PRE_INTENSITY_VH = 4
PRE_INTENSITY_VV = 5
POST_INTENSITY_VH = 6
POST_INTENSITY_VV = 7
DIFFERENCE_VV = 8
DIFFERENCE_VH = 9

CHANNEL_NAMES = (
    "pre_coherence_vh", "pre_coherence_vv", "co_coherence_vh", "co_coherence_vv",
    "pre_intensity_vh", "pre_intensity_vv", "post_intensity_vh", "post_intensity_vv",
    "intensity_difference_vv", "intensity_difference_vh", "coherence_difference_vv", "coherence_difference_vh",
)
CHANNELS = {
    "none": [0, 1, 2, 3, 4, 5, 6, 7],
    "intensity": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "coherence": [0, 1, 2, 3, 4, 5, 6, 7, 10, 11],
    "both": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
}
NORMALISATION = Path(__file__).with_name("normalisation.json")


def add_intensity_differences(image):
    if image.ndim != 3 or image.shape[0] != 8:
        raise ValueError(f"Expected an (8, height, width) array, got {image.shape}")
    difference_vv = image[POST_INTENSITY_VV] - image[PRE_INTENSITY_VV]
    difference_vh = image[POST_INTENSITY_VH] - image[PRE_INTENSITY_VH]
    return np.concatenate([image, difference_vv[np.newaxis], difference_vh[np.newaxis]])


def add_coherence_differences(image):
    if image.ndim != 3 or image.shape[0] != 8:
        raise ValueError(f"Expected an (8, height, width) array, got {image.shape}")
    difference_vv = image[PRE_COHERENCE_VV] - image[CO_COHERENCE_VV]
    difference_vh = image[PRE_COHERENCE_VH] - image[CO_COHERENCE_VH]
    return np.concatenate([image, difference_vv[np.newaxis], difference_vh[np.newaxis]])


def add_all_differences(image):
    return np.concatenate([add_intensity_differences(image), add_coherence_differences(image)[DIFFERENCE_VV:]])


@lru_cache
def load_normalisation():
    statistics = json.loads(NORMALISATION.read_text())
    mean = np.array(statistics["mean"], dtype=np.float32)[:, np.newaxis, np.newaxis]
    std = np.array(statistics["std"], dtype=np.float32)[:, np.newaxis, np.newaxis]
    return mean, std


def prepare_input(image, differences="none"):
    channels = CHANNELS[differences]
    mean, std = load_normalisation()
    image = (add_all_differences(image)[channels] - mean[channels]) / std[channels]
    return np.nan_to_num(image, nan=0.0)
