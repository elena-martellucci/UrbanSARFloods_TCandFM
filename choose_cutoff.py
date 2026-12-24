"""Choose the flooded-urban decision cut-off of trained U-Net or TerraMind models on the validation tiles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cutoff import cutoff_file
from dataset import IGNORE_LABEL, UrbanSARFloods
from metrics import scores
from train_unet import PreparedTiles, build_model, model_label, pick_device

COLUMNS = ("FU_f1", "FU_precision", "FU_recall", "FO_f1", "NF_f1", "macro_f1")
CUTOFFS = [round(0.1 * step - 10, 1) for step in range(301)]


def load_run(state, tiles, device):
    config = state["config"]
    if "encoder" in config:
        model = build_model(config["encoder"], config["differences"])
        prepared = PreparedTiles(tiles, config["differences"])
    else:
        from terramind_model import build_terramind
        from train_terramind import ValidationWindows
        model = build_terramind(config)
        prepared = ValidationWindows(tiles, config["differences"])
    model.load_state_dict(state["model"])
    return model.to(device), prepared


def run_label(config):
    if "encoder" in config:
        return model_label(config)
    from terramind_model import terramind_label
    return terramind_label(config)


@torch.no_grad()
def margin_counts(model, loader, device):
    model.eval()
    edges = torch.tensor(CUTOFFS, device=device)
    counts = torch.zeros(6 * (len(CUTOFFS) + 1), dtype=torch.int64, device=device)
    for *inputs, labels in loader:
        logits = model(*(tensor.to(device) for tensor in inputs))
        labels = labels.to(device)
        other_score, other_class = logits[:, :2].max(dim=1)
        passed = torch.bucketize(logits[:, 2] - other_score, edges, right=True)
        index = (2 * labels + other_class) * (len(CUTOFFS) + 1) + passed
        counts += torch.bincount(index[labels != IGNORE_LABEL], minlength=len(counts))
    return counts.reshape(3, 2, -1).cpu().numpy()


def confusion_per_cutoff(counts):
    flooded_urban = counts[:, :, ::-1].cumsum(axis=2)[:, :, ::-1][:, :, 1:]
    other = counts.sum(axis=2, keepdims=True) - flooded_urban
    return np.concatenate([other, flooded_urban.sum(axis=1, keepdims=True)], axis=1).transpose(2, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="For example checkpoints/unet_none_seed0/last.pt")
    parser.add_argument("--data-root", default="data/urban_sar_floods")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    tiles = UrbanSARFloods(args.data_root, "val")
    highest_class = CUTOFFS.index(0.0)

    for checkpoint in map(Path, args.checkpoints):
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        config = state["config"]
        model, prepared = load_run(state, tiles, device)
        loader = DataLoader(prepared, batch_size=args.batch_size, num_workers=args.workers)
        confusions = confusion_per_cutoff(margin_counts(model, loader, device))
        results = [scores(confusion) for confusion in confusions]
        best = int(np.nanargmax([result["FU_f1"] for result in results]))

        print(f"\n{config['name']} | {checkpoint.name} | epoch {state['epoch']} | {len(tiles)} validation tiles")
        print(f"{'Cut-off':>8}" + "".join(f"{column:>14}" for column in COLUMNS))
        for index in sorted({best, *range(50, 251, 10)}):
            notes = [note for note, shown in (("highest class, as in training", index == highest_class),
                                              ("best", index == best)) if shown]
            print(f"{CUTOFFS[index]:8.1f}" + "".join(f"{results[index][column]:14.4f}" for column in COLUMNS)
                  + "  " + ", ".join(notes))

        output = cutoff_file(checkpoint, config)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "model": run_label(config),
            "differences": config["differences"],
            "seed": config["seed"],
            "epoch": state["epoch"],
            "cutoff": CUTOFFS[best],
            "cutoffs": CUTOFFS,
            "confusion": confusions.tolist(),
        }) + "\n")
        print(f"Best cut-off {CUTOFFS[best]}: FU F1 {results[best]['FU_f1']:.4f},"
              f" against {results[highest_class]['FU_f1']:.4f} with the highest class. Wrote {output}")
        if best in (0, len(CUTOFFS) - 1):
            print("The best cut-off is at the edge of the tested range, so the true best may lie outside it.")


if __name__ == "__main__":
    main()
