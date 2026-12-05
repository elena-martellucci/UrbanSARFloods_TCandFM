"""Test the complete TerraMind E2/E4 forward pass on LIACS."""

import argparse

import torch
from torch.nn import functional as F

from dataset import IGNORE_LABEL, UrbanSARFloods
from temporal_features import CHANNELS
from terramind_inputs import prepare_terramind_inputs
from terramind_model import TerraMindSegmentation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/smoke_flooded")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--differences", choices=tuple(CHANNELS), default="none")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA GPU required.")

    image, labels = UrbanSARFloods(args.data_root, "train")[args.index]

    # Use the same 256 x 256 center crop as the original smoke test.
    h, w = labels.shape
    row, col = (h - 256) // 2, (w - 256) // 2
    image = image[:, row:row + 256, col:col + 256]
    labels = labels[row:row + 256, col:col + 256].copy()

    # Report how many pixels are ignored because SAR data is missing.
    missing = (labels == IGNORE_LABEL).sum().item()
    print(f"Missing pixels: {missing}/{labels.size} ({missing / labels.size:.2%})")

    before, after, auxiliary = prepare_terramind_inputs(
        image, differences=args.differences
    )

    device = "cuda"
    before = torch.from_numpy(before).unsqueeze(0).to(device)
    after = torch.from_numpy(after).unsqueeze(0).to(device)
    auxiliary = torch.from_numpy(auxiliary).unsqueeze(0).to(device)
    target = torch.from_numpy(labels).unsqueeze(0).long().to(device)

    print("Loading TerraMind...", flush=True)
    model = TerraMindSegmentation(
        differences=args.differences
    ).to(device)

    
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3,
    )

    auxiliary_before = model.auxiliary[0].weight.detach().clone()
    decoder_before = model.decoder[0].weight.detach().clone()

    torch.cuda.reset_peak_memory_stats()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    logits = model(before, after, auxiliary)
    loss = F.cross_entropy(logits, target, ignore_index=IGNORE_LABEL)

    assert logits.shape == (1, 3, 256, 256)
    assert torch.isfinite(loss).item(), "Loss must be finite."

    loss.backward()
    optimizer.step()

    auxiliary_updated = not torch.equal(
        auxiliary_before, model.auxiliary[0].weight
    )
    decoder_updated = not torch.equal(
        decoder_before, model.decoder[0].weight
    )
    encoder_frozen = all(
        not p.requires_grad and p.grad is None
        for p in model.encoder.parameters()
    )

    print("Differences:", args.differences)
    print("Output:", tuple(logits.shape))
    print("Loss:", loss.item())
    print("Auxiliary weights updated:", auxiliary_updated)
    print("Decoder weights updated:", decoder_updated)
    print("Encoder remained frozen:", encoder_frozen)
    print(
        "Peak allocated CUDA memory:",
        round(torch.cuda.max_memory_allocated() / 2**20),
        "MiB",
    )

    assert auxiliary_updated
    assert decoder_updated
    assert encoder_frozen
    print("Training step successful!")



if __name__ == "__main__":
    main()
