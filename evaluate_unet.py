"""Score a trained U-Net per flood event on the validation tiles or on the test frames."""

import argparse
import csv
import json
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cutoff import chosen_cutoff, evaluation_name
from dataset import UrbanSARFloods, UrbanSARFloodsTest
from metrics import scores
from train_unet import PreparedTiles, build_model, confusion_per_tile, model_label, pick_device

COLUMNS = ("FU_f1", "FU_precision", "FU_recall", "FO_f1", "NF_f1", "macro_f1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="For example checkpoints/unet_none_seed0/best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--cutoff", action="store_true",
                        help="Use the flooded-urban cut-off that choose_cutoff.py chose for this checkpoint")
    parser.add_argument("--data-root", help="Default: data/urban_sar_floods (val) or data/urban_sar_floods_test (test)")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    state = torch.load(args.checkpoint, map_location=device)
    config = state["config"]
    model = build_model(config["encoder"], config["differences"]).to(device)
    model.load_state_dict(state["model"])
    cutoff = chosen_cutoff(args.checkpoint, state) if args.cutoff else None
    output = evaluation_name(args.split, args.checkpoint, args.cutoff)

    if args.split == "val":
        tiles = UrbanSARFloods(args.data_root or "data/urban_sar_floods", "val")
        names = [path.name.removesuffix("_GT.tif") for path in tiles.mask_paths]
    else:
        tiles = UrbanSARFloodsTest(args.data_root or "data/urban_sar_floods_test")
        names = tiles.names
    loader = DataLoader(PreparedTiles(tiles, config["differences"]), batch_size=args.batch_size,
                        num_workers=args.workers)
    confusions = confusion_per_tile(model, loader, device, cutoff)

    events = {}
    for name, confusion in zip(names, confusions):
        event = re.sub(r"_\d$", "", name.split("_ID_")[0])
        events[event] = events.get(event, 0) + confusion

    results = Path("results/runs") / config["name"]
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{output}.json").write_text(json.dumps({
        "model": model_label(config),
        "differences": config["differences"],
        "seed": config["seed"],
        "epoch": state["epoch"],
        "split": args.split,
        "cutoff": cutoff,
        "confusion": {event: confusion.tolist() for event, confusion in events.items()},
    }, indent=2) + "\n")
    with open(results / f"{output}_tiles.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("tile", "FU_hits", "FU_false_alarms", "FU_misses"))
        for name, confusion in zip(names, confusions):
            writer.writerow((name, confusion[2, 2], confusion[:2, 2].sum(), confusion[2, :2].sum()))

    print(f"{config['name']} | epoch {state['epoch']} | {args.split} | {len(names)} tiles | "
          + (f"cut-off {cutoff}" if args.cutoff else "highest class"))
    print(f"{'Event':<28}" + "".join(f"{column:>14}" for column in COLUMNS))
    for event, confusion in events.items():
        result = scores(confusion)
        print(f"{event:<28}" + "".join(f"{result[column]:14.4f}" for column in COLUMNS))
    print("Wrote", results / f"{output}.json", "and", results / f"{output}_tiles.csv")


if __name__ == "__main__":
    main()
