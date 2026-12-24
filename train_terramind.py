"""Train TerraMind Tiny segmentation models for E2 and E4."""

import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from dataset import IGNORE_LABEL, UrbanSARFloods
from metrics import confusion_matrix, scores
from temporal_features import CHANNELS
from terramind_dataset import PreparedTerraMindTiles
from terramind_inputs import prepare_terramind_inputs
from terramind_model import ENCODER_WEIGHTS, TerraMindSegmentation, terramind_label
from fu_sampler import build_fu_sampler


HISTORY_COLUMNS = (
    "epoch", "train_loss", "seconds",
    "val_FU_f1", "val_FU_precision", "val_FU_recall",
    "val_FO_f1", "val_NF_f1", "val_macro_f1",
)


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


@torch.no_grad()
def validate(model, loader, device):
    """Accumulate the confusion matrix over all validation windows."""
    model.eval()
    total = np.zeros((3, 3), dtype=np.int64)

    for before, after, auxiliary, labels in loader:
        logits = model(
            before.to(device),
            after.to(device),
            auxiliary.to(device),
        )

        predictions = logits.argmax(dim=1).cpu().numpy()

        for ground_truth, prediction in zip(labels.numpy(), predictions):
            total += confusion_matrix(ground_truth, prediction)

    return scores(total)


def save_checkpoint(path, model, optimizer, epoch, best, args):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best": best,
            "config": vars(args),
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-root", default="data/urban_sar_floods"
    )
    parser.add_argument(
        "--differences",
        choices=tuple(CHANNELS),
        default="none",
    )
    parser.add_argument(
        "--encoder-weights",
        choices=ENCODER_WEIGHTS,
        default="pretrained",
        help="random keeps the architecture without the pretraining, as a control.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument(
        "--class-weights",
        type=float,
        nargs=3,
        default=None,
        help="Optional NF FO FU weights; default is unweighted loss.",
    )

    parser.add_argument("--validate-every", type=int, default=1)
    parser.add_argument("--max-tiles", type=int)
    parser.add_argument(
        "--fu-fraction",
        type=float,
        default=None,
        help="Target FU-containing tile sampling fraction; disabled by default.",
    )
    parser.add_argument(
        "--fu-indices",
        default="data/fu_train_indices.npy",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.crop_size != 256:
        parser.error("Current TerraMind implementation requires 256x256 crops.")

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    if args.validate_every < 1:
        parser.error("--validate-every must be positive.")

    if args.class_weights is not None and any(
        weight <= 0 for weight in args.class_weights
    ):
        parser.error("Class weights must be positive.")

    args.name = args.name or (
        f"{terramind_label(vars(args))}_{args.differences}_seed{args.seed}"
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for TerraMind training.")

    device = "cuda"

    checkpoints = Path("checkpoints") / args.name
    results = Path("results/runs") / args.name

    checkpoints.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    train_tiles = UrbanSARFloods(args.data_root, "train")
    val_tiles = UrbanSARFloods(args.data_root, "val")

    if args.max_tiles is not None:
        if args.max_tiles < 1:
            parser.error("--max-tiles must be positive.")
        train_tiles = Subset(
            train_tiles, range(min(args.max_tiles, len(train_tiles)))
        )
        val_tiles = Subset(
            val_tiles, range(min(args.max_tiles, len(val_tiles)))
        )

    train_set = PreparedTerraMindTiles(
        train_tiles,
        differences=args.differences,
        crop_size=args.crop_size,
    )

    val_set = ValidationWindows(
        val_tiles,
        differences=args.differences,
        window_size=256,
    )

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "persistent_workers": args.workers > 0,
        "pin_memory": True,
    }

    sampler = None

    if args.fu_fraction is not None:
        if args.max_tiles is not None:
            parser.error(
                "FU-aware sampling currently requires the full training dataset."
            )

        sampler = build_fu_sampler(
            dataset_size=len(train_set),
            fu_indices_path=args.fu_indices,
            seed=args.seed,
            fu_fraction=args.fu_fraction,
        )

    train_loader = DataLoader(
        train_set,
        shuffle=sampler is None,
        sampler=sampler,
        **loader_options,
    )
    val_loader = DataLoader(
        val_set, shuffle=False, **loader_options
    )

    print(
        f"Loading TerraMind Tiny with {args.encoder_weights} encoder weights...",
        flush=True,
    )

    model = TerraMindSegmentation(
        differences=args.differences,
        encoder_weights=args.encoder_weights,
    ).to(device)

    trainable = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.Adam(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    weights = None
    if args.class_weights is not None:
        weights = torch.tensor(
            args.class_weights, dtype=torch.float32, device=device
        )

    criterion = nn.CrossEntropyLoss(
        weight=weights,
        ignore_index=IGNORE_LABEL,
    )

    first_epoch = 1
    best = None

    last_checkpoint = checkpoints / "last.pt"

    if args.resume and last_checkpoint.exists():
        state = torch.load(
            last_checkpoint,
            map_location=device,
            weights_only=False,
        )

        previous = state["config"]
        for key in (
            "differences", "seed", "batch_size", "crop_size",
            "learning_rate", "weight_decay", "class_weights",
            "max_tiles","fu_fraction", "fu_indices"
        ):
            if previous[key] != getattr(args, key):
                parser.error(f"Cannot resume: {key} has changed.")

        if previous.get("encoder_weights", "pretrained") != args.encoder_weights:
            parser.error("Cannot resume: encoder_weights has changed.")

        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"] + 1
        best = state["best"]

        print(f"Resuming from epoch {first_epoch}", flush=True)

    else:
        if args.resume:
            print("No checkpoint found; starting a new run.")

        (results / "config.json").write_text(
            json.dumps(vars(args), indent=2) + "\n"
        )

        with open(results / "history.csv", "w", newline="") as file:
            csv.writer(file).writerow(HISTORY_COLUMNS)

    print(
        f"Run {args.name} | device {device}"
        f" | train tiles {len(train_tiles)}"
        f" | val tiles {len(val_tiles)}"
        f" | val windows {len(val_set)}",
        flush=True,
    )

    print(
        "Class weights:",
        args.class_weights if args.class_weights else "unweighted",
        flush=True,
    )

    for epoch in range(first_epoch, args.epochs + 1):
        start = perf_counter()
        model.train()

        loss_sum = 0.0
        batches = 0

        for before, after, auxiliary, labels in train_loader:
            # Skip crops where every pixel is invalid.
            if not (labels != IGNORE_LABEL).any():
                continue

            before = before.to(device, non_blocking=True)
            after = after.to(device, non_blocking=True)
            auxiliary = auxiliary.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(before, after, auxiliary)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            batches += 1

        if batches == 0:
            raise RuntimeError("No valid training batches in this epoch.")

        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / batches, 5),
        }

        if epoch % args.validate_every == 0 or epoch == args.epochs:
            result = validate(model, val_loader, device)

            for column in HISTORY_COLUMNS:
                if column.startswith("val_"):
                    key = column.removeprefix("val_")
                    row[column] = round(result[key], 5)

            if best is None or result["FU_f1"] > best:
                best = result["FU_f1"]

                save_checkpoint(
                    checkpoints / "best.pt",
                    model, optimizer, epoch, best, args,
                )

        save_checkpoint(
            checkpoints / "last.pt",
            model, optimizer, epoch, best, args,
        )

        row["seconds"] = round(perf_counter() - start, 1)

        with open(results / "history.csv", "a", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=HISTORY_COLUMNS
            )
            writer.writerow(row)

        print(
            " | ".join(
                f"{column} {row[column]}"
                for column in HISTORY_COLUMNS
                if column in row
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
