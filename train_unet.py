"""Train U-Net on UrbanSARFloods with the original bands or with added difference maps."""

import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from cutoff import predict
from dataset import IGNORE_LABEL, UrbanSARFloods
from metrics import confusion_matrix, scores
from temporal_features import CHANNELS, NORMALISATION, prepare_input

HISTORY_COLUMNS = ("epoch", "train_loss", "seconds", "val_FU_f1", "val_FU_precision", "val_FU_recall",
                   "val_FO_f1", "val_NF_f1", "val_macro_f1")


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


@torch.no_grad()
def confusion_per_tile(model, loader, device, cutoff=None):
    model.eval()
    confusions = []
    for images, labels in loader:
        predictions = predict(model(images.to(device)), cutoff).cpu().numpy()
        confusions += [confusion_matrix(tile_labels, tile_predictions)
                       for tile_labels, tile_predictions in zip(labels.numpy(), predictions)]
    return np.stack(confusions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/urban_sar_floods")
    parser.add_argument("--differences", choices=tuple(CHANNELS), default="none",
                        help="Difference maps to append to the eight original bands")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", help="Run name (default: unet_<differences>_seed<seed>)")
    parser.add_argument("--encoder", default="resnet34")
    parser.add_argument("--encoder-weights",
                        help="Pretrained encoder weights, for example imagenet (default: train from scratch)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weights", type=float, nargs=3,
                        help="Cross-entropy weights for NF, FO and FU (default: square root of the inverse class frequency in training)")
    parser.add_argument("--validate-every", type=int, default=1, help="Validate every this many epochs")
    parser.add_argument("--max-tiles", type=int, help="Use only the first tiles of each split, for a quick check")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Continue from the last checkpoint of this run")
    args = parser.parse_args()

    args.name = args.name or f"{model_label(vars(args))}_{args.differences}_seed{args.seed}"
    if args.class_weights is None:
        class_pixels = np.array(json.loads(NORMALISATION.read_text())["class_pixels"])
        args.class_weights = np.sqrt(class_pixels[0] / class_pixels).round(2).tolist()
    device = pick_device(args.device)
    checkpoints = Path("checkpoints") / args.name
    results = Path("results/runs") / args.name
    checkpoints.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_set = PreparedTiles(UrbanSARFloods(args.data_root, "train"), args.differences, args.crop_size)
    val_set = PreparedTiles(UrbanSARFloods(args.data_root, "val"), args.differences)
    if args.max_tiles:
        train_set = Subset(train_set, range(min(args.max_tiles, len(train_set))))
        val_set = Subset(val_set, range(min(args.max_tiles, len(val_set))))
    keep_workers = args.workers > 0
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              persistent_workers=keep_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers,
                            persistent_workers=keep_workers)

    model = build_model(args.encoder, args.differences, args.encoder_weights).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(args.class_weights, dtype=torch.float32, device=device),
                                    ignore_index=IGNORE_LABEL)

    first_epoch = 1
    best = None
    if args.resume and (checkpoints / "last.pt").exists():
        state = torch.load(checkpoints / "last.pt", map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"] + 1
        best = state["best"]
    else:
        (results / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
        with open(results / "history.csv", "w", newline="") as file:
            csv.writer(file).writerow(HISTORY_COLUMNS)

    print(f"Run {args.name} | device {device} | encoder weights {args.encoder_weights or 'none'}"
          f" | input channels {len(CHANNELS[args.differences])}"
          f" | train tiles {len(train_set)} | val tiles {len(val_set)}", flush=True)
    print("Class weights [NF, FO, FU]:", [round(weight, 3) for weight in args.class_weights], flush=True)

    for epoch in range(first_epoch, args.epochs + 1):
        start = perf_counter()
        model.train()
        loss_sum = 0.0
        batches = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if not (labels != IGNORE_LABEL).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            batches += 1
        row = {"epoch": epoch, "train_loss": round(loss_sum / batches, 5)}

        state = {"model": model.state_dict(), "epoch": epoch, "best": best, "config": vars(args)}
        if epoch % args.validate_every == 0 or epoch == args.epochs:
            result = scores(confusion_per_tile(model, val_loader, device).sum(axis=0))
            row.update({column: round(result[column.removeprefix("val_")], 5)
                        for column in HISTORY_COLUMNS if column.startswith("val_")})
            if best is None or result["FU_f1"] > best:
                best = state["best"] = result["FU_f1"]
                torch.save(state, checkpoints / "best.pt")
        torch.save({**state, "optimizer": optimizer.state_dict()}, checkpoints / "last.pt")

        row["seconds"] = round(perf_counter() - start, 1)
        with open(results / "history.csv", "a", newline="") as file:
            csv.DictWriter(file, HISTORY_COLUMNS).writerow(row)
        print(" | ".join(f"{column} {row[column]}" for column in HISTORY_COLUMNS if column in row), flush=True)


if __name__ == "__main__":
    main()
