"""Evaluate TerraMind E2/E4 by flood event on validation or test data."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cutoff import chosen_cutoff, evaluation_name, predict
from dataset import UrbanSARFloods, UrbanSARFloodsTest
from metrics import confusion_matrix, scores
from terramind_model import TerraMindSegmentation
from train_terramind import ValidationWindows


COLUMNS = (
    "FU_f1", "FU_precision", "FU_recall",
    "FO_f1", "NF_f1", "macro_f1",
)


@torch.no_grad()
def confusion_per_tile(model, loader, device, windows_per_tile=4, cutoff=None):
    """Combine 256x256 window predictions into tile confusion matrices."""
    model.eval()
    confusions = []
    current = np.zeros((3, 3), dtype=np.int64)
    window_count = 0

    for before, after, auxiliary, labels in loader:
        logits = model(
            before.to(device),
            after.to(device),
            auxiliary.to(device),
        )
        predictions = predict(logits, cutoff).cpu().numpy()

        for ground_truth, prediction in zip(labels.numpy(), predictions):
            current += confusion_matrix(ground_truth, prediction)
            window_count += 1

            if window_count == windows_per_tile:
                confusions.append(current)
                current = np.zeros((3, 3), dtype=np.int64)
                window_count = 0

    if window_count:
        raise RuntimeError("Incomplete final tile during evaluation.")

    return confusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--cutoff",
        action="store_true",
        help="Use the flooded-urban cut-off that choose_cutoff.py chose for this checkpoint",
    )
    parser.add_argument("--data-root")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    state = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    config = state["config"]
    differences = config["differences"]

    if differences not in ("none", "intensity"):
        parser.error(f"Unsupported TerraMind differences: {differences}")

    model = TerraMindSegmentation(
        use_differences=(differences == "intensity")
    ).to(device)
    model.load_state_dict(state["model"])

    cutoff = chosen_cutoff(args.checkpoint, state) if args.cutoff else None
    output_name = evaluation_name(args.split, args.checkpoint, args.cutoff)

    if args.split == "val":
        tiles = UrbanSARFloods(
            args.data_root or "data/urban_sar_floods", "val"
        )
        names = [
            path.name.removesuffix("_GT.tif")
            for path in tiles.mask_paths
        ]
    else:
        tiles = UrbanSARFloodsTest(
            args.data_root or "data/urban_sar_floods_test",
            size=512,
        )
        names = tiles.names

    # Each source tile is evaluated as four 256x256 windows.
    windows = ValidationWindows(
        tiles,
        use_differences=(differences == "intensity"),
        window_size=256,
    )

    loader = DataLoader(
        windows,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=False,
    )

    confusions = confusion_per_tile(
        model, loader, device, windows_per_tile=4, cutoff=cutoff
    )

    if len(confusions) != len(names):
        raise RuntimeError(
            f"Expected {len(names)} tile results, "
            f"got {len(confusions)}."
        )

    events = {}
    for name, confusion in zip(names, confusions):
        event = re.sub(r"_\d$", "", name.split("_ID_")[0])
        events[event] = events.get(event, 0) + confusion

    results = Path("results/runs") / config["name"]
    results.mkdir(parents=True, exist_ok=True)

    output = {
        "model": "terramind",
        "differences": differences,
        "seed": config["seed"],
        "epoch": state["epoch"],
        "split": args.split,
        "cutoff": cutoff,
        "confusion": {
            event: matrix.tolist()
            for event, matrix in events.items()
        },
    }

    json_path = results / f"{output_name}.json"
    json_path.write_text(json.dumps(output, indent=2) + "\n")

    csv_path = results / f"{output_name}_tiles.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ("tile", "FU_hits", "FU_false_alarms", "FU_misses")
        )
        for name, matrix in zip(names, confusions):
            writer.writerow((
                name,
                matrix[2, 2],
                matrix[:2, 2].sum(),
                matrix[2, :2].sum(),
            ))

    print(
        f"{config['name']} | epoch {state['epoch']} "
        f"| {args.split} | {len(names)} tiles | "
        + (f"cut-off {cutoff}" if args.cutoff else "highest class")
    )
    print(
        f"{'Event':<28}"
        + "".join(f"{column:>14}" for column in COLUMNS)
    )
    for event, matrix in events.items():
        result = scores(matrix)
        print(
            f"{event:<28}"
            + "".join(f"{result[column]:14.4f}" for column in COLUMNS)
        )

    print("Wrote", json_path, "and", csv_path)


if __name__ == "__main__":
    main()
