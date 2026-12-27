"""The U-Net and its input tiles, and loading and scoring a trained U-Net or TerraMind model."""

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import Dataset

from floodseg.data import CHANNELS, prepare_input
from floodseg.evaluation import confusion_matrix, predict


class PreparedTiles(Dataset):
    def __init__(self, tiles, differences, crop_size=None):
        self.tiles = tiles
        self.differences = differences
        self.crop_size = crop_size

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        image, labels = self.tiles[index]
        size = self.crop_size
        if size:
            row = torch.randint(labels.shape[0] - size + 1, ()).item()
            col = torch.randint(labels.shape[1] - size + 1, ()).item()
            image = image[:, row:row + size, col:col + size]
            labels = labels[row:row + size, col:col + size]
        image = torch.from_numpy(prepare_input(image, self.differences))
        labels = torch.from_numpy(np.ascontiguousarray(labels))
        if size:
            turns = torch.randint(4, ()).item()
            image = torch.rot90(image, turns, dims=(1, 2))
            labels = torch.rot90(labels, turns, dims=(0, 1))
            if torch.rand(()).item() < 0.5:
                image = image.flip(2)
                labels = labels.flip(1)
        return image, labels


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_model(encoder, differences, weights=None):
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=len(CHANNELS[differences]), classes=3)


def model_label(config):
    weights = config.get("encoder_weights")
    return f"unet_{weights}" if weights else "unet"


def load_run(state, tiles, device):
    config = state["config"]
    if "encoder" in config:
        model = build_model(config["encoder"], config["differences"])
        prepared = PreparedTiles(tiles, config["differences"])
    else:
        from floodseg.terramind import ValidationWindows, build_terramind
        model = build_terramind(config)
        prepared = ValidationWindows(tiles, config["differences"])
    model.load_state_dict(state["model"])
    return model.to(device), prepared


def run_label(config):
    if "encoder" in config:
        return model_label(config)
    from floodseg.terramind import terramind_label
    return terramind_label(config)


@torch.no_grad()
def confusion_per_tile(model, loader, device, cutoff=None, windows_per_tile=1):
    model.eval()
    confusions = []
    for *inputs, labels in loader:
        predictions = predict(model(*(tensor.to(device) for tensor in inputs)), cutoff).cpu().numpy()
        confusions += [confusion_matrix(tile_labels, tile_predictions)
                       for tile_labels, tile_predictions in zip(labels.numpy(), predictions)]
    return np.stack(confusions).reshape(-1, windows_per_tile, 3, 3).sum(axis=1)
