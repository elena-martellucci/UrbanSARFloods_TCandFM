# UrbanSARFloods — Temporal Change & Foundation Models

Urban Computing | Group 15

## Project overview

We investigate urban flood segmentation using Sentinel-1 SAR imagery. We compare a conventional U-Net and a pretrained SAR-capable foundation model, each with and without explicit temporal-change features. We evaluate performance on held-out flood events.

## Results

Flooded-urban F1 on the three held-out test floods, as the mean over the floods, with the mean ± standard deviation over three seeds:

| Model and input | Best epoch, highest class | Final epoch, chosen cut-off |
| --- | ---: | ---: |
| U-Net | 0.272 ± 0.044 | 0.280 ± 0.014 |
| U-Net + intensity differences | 0.239 ± 0.015 | 0.241 ± 0.043 |
| U-Net + coherence differences | 0.239 ± 0.039 | 0.251 ± 0.021 |
| TerraMind | 0.393 ± 0.033 | 0.436 ± 0.024 |
| TerraMind + intensity differences | 0.414 ± 0.060 | 0.425 ± 0.031 |
| TerraMind + coherence differences | 0.400 ± 0.055 | 0.421 ± 0.012 |

TerraMind is ahead of the U-Net by 0.12 to 0.16, and every TerraMind run beats every U-Net run. The difference maps change the flooded-urban F1 by −0.04 to +0.02, so they give no gain in either model. The interaction is 0.053 ± 0.048 for intensity differences with the highest class and 0.028 ± 0.035 with the cut-off, which is about one standard error from zero. `python summarise_results.py --split test` prints these tables from the files in `results/runs`, and `--cutoff` gives the second column.

## Setup

Use Python 3.11 or newer. The data loader was tested with Python 3.11.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `python3` points to a version older than 3.11, use the command for your newer installation, such as `python3.12`, when creating the environment.

## Dataset

Download `urban_sar_floods.tar.gz` from the [UrbanSARFloods release on Hugging Face](https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/blob/main/urban_sar_floods.tar.gz). This is the approximately 38 GB training and validation archive. See the [official dataset README](https://github.com/jie666-6/UrbanSARFloods) for the dataset description and separate test downloads.

Extract the archive so the project has this structure:

```text
data/
└── urban_sar_floods/
    ├── 01_NF/
    ├── 02_FO/
    ├── 03_FU/
    ├── Train_dataset.txt
    └── Valid_dataset.txt
```

Each class folder contains `SAR/` and `GT/` subfolders. Git ignores `data/`, so each collaborator needs a local copy of the dataset.

For the test set, download the four folders in `testing_case_orig/` from the same Hugging Face page into `data/urban_sar_floods_test/`, one folder per frame. Each holds one full-frame `_SAR.tif` and `_GT.tif`, about 31 GB together. `UrbanSARFloodsTest` in `dataset.py` reads them as 512 × 512 windows with the same labels as the training loader.

## Check the loader

Run this from the repository root to load one tile from each split:

```bash
python - <<'PY'
from dataset import UrbanSARFloods

for split in ("train", "val"):
    dataset = UrbanSARFloods("data/urban_sar_floods", split)
    image, mask = dataset[0]
    print(f"{split}: {len(dataset)} tiles")
    print(f"  Image: {image.shape}, {image.dtype}")
    print(f"  Mask:  {mask.shape}, {mask.dtype}")
PY
```

Each sample returns the original eight SAR bands as a `float32` array of shape `(8, 512, 512)` and an `int64` mask of shape `(512, 512)`. Mask labels are `0` for non-flooded, `1` for flooded open area, `2` for flooded urban area, and `255` for pixels without SAR data. The loader preserves the original SAR values for computing intensity differences before normalisation.

To inspect a specific image and mask, run `python inspect_tile.py path/to/tile_SAR.tif path/to/tile_GT.tif`.

## Missing pixels

```bash
python check_missing_pixels.py
```

| | Training | Validation |
| --- | ---: | ---: |
| Tiles | 4,501 | 1,970 |
| Tiles with missing pixels | 1,286 | 537 |
| Tiles without any valid pixel | 41 | 13 |
| Tiles more than 50% missing | 726 (16.1%) | 286 (14.5%) |
| Missing pixels, also the mean missing share per tile | 15.6% | 14.0% |
| Mean missing share in tiles with missing pixels | 54.7% | 51.2% |
| Flooded-urban pixels that are missing | 0 | 0 |
| Flooded-urban pixels in tiles with missing pixels | 29.2% | 25.5% |

About 72% of the tiles are complete. In the other tiles the missing share is spread evenly from 10% to 90%, with more tiles close to 0% and close to 100%. Every flood event has missing pixels, from 0.8% (Lumberton) to 45.8% (Beira), and non-flooded tiles are affected most (18.7% missing, against 5.5% in `02_FO` and 4.4% in `03_FU`). The missing share of every tile is in [missing_pixels_per_tile.csv](results/dataset/missing_pixels_per_tile.csv).

A pixel is missing when any of its eight bands is NaN. The loader keeps these tiles instead of skipping them: the image keeps its NaN values, and the mask has the label `IGNORE_LABEL` (255) at those pixels, which is passed to the loss as `ignore_index`. Compute the difference maps first, then replace the remaining NaN values before the image enters the model. The 54 tiles without any valid pixel are listed in `empty_tiles.txt` and left out, so the loader returns 4,460 training and 1,957 validation tiles. Full output: [missing_pixels_check.log](results/dataset/missing_pixels_check.log).

## Band order

```bash
python check_band_order.py --tiles 1000
```

| Band | Content |
| ---: | --- |
| 1 | Pre-event coherence, VH |
| 2 | Pre-event coherence, VV |
| 3 | Co-event coherence, VH |
| 4 | Co-event coherence, VV |
| 5 | Pre-event intensity, VH (dB) |
| 6 | Pre-event intensity, VV (dB) |
| 7 | Post-event intensity, VH (dB) |
| 8 | Post-event intensity, VV (dB) |

The script averages each band per ground-truth class over the flooded-urban training tiles, ignoring NaN pixels. On all 471 of them:

- Bands 1–4 lie between 0 and 1 and bands 5–8 between −60 and 7, so the first four are coherence and the last four are intensity in dB.
- Bands 6 and 8 are about 6 dB brighter than bands 5 and 7, as expected for VV against VH.
- Over flooded open areas, bands 7 and 8 are about 7 dB darker than bands 5 and 6, so they are the post-event images.
- Over flooded urban areas, bands 1 and 2 are 0.30 and 0.35 higher than bands 3 and 4, and all but 19 of the 363,550 flooded-urban pixels exceed the paper's labelling threshold of 0.3 in at least one polarisation. Bands 1 and 2 are therefore the pre-event coherence.

The VH-before-VV order inside the two coherence pairs is assumed to match the intensity pairs. The statistics are consistent with that order but cannot prove it. The per-band means in the dataset's own `data_norm.txt` follow the same pattern. Full output: [band_order_check.log](results/temporal/band_order_check.log).

## Temporal-difference features

`add_intensity_differences` in `temporal_features.py` appends two maps to the eight original bands: post-event minus pre-event intensity for VV, then for VH. Both are computed on the original dB values, before normalisation, so each map is the log-ratio of the two intensities. The result has ten channels and keeps the original band order.

```python
from dataset import UrbanSARFloods
from temporal_features import add_intensity_differences

image, mask = UrbanSARFloods("data/urban_sar_floods", "train")[0]
image = add_intensity_differences(image)  # shape (10, 512, 512)
```

`add_coherence_differences` does the same for coherence: pre-event minus co-event for VV, then for VH, so a drop in coherence is positive. `add_all_differences` appends all four maps, which gives twelve channels. Missing pixels stay NaN in every map.

To plot the pre-event, post-event and difference images of one tile beside its mask (this needs matplotlib, which is in `requirements.txt`):

```bash
python plot_temporal_example.py data/urban_sar_floods/03_FU/SAR/20230805_Hebei_1_ID_18_23_SAR.tif data/urban_sar_floods/03_FU/GT/20230805_Hebei_1_ID_18_23_GT.tif
```

![Pre-event, post-event and difference intensity for one training tile](results/temporal/20230805_Hebei_1_ID_18_23.png)

The example is a training tile without NaN pixels that contains both flood classes. Flooded open areas turn dark after the event and appear blue in the difference maps. The flooded urban areas become brighter in VV.

Add `--coherence` to plot the pre-event and co-event coherence and their difference instead:

![Pre-event, co-event and difference coherence for the same tile](results/temporal/20230805_Hebei_1_ID_18_23_coherence.png)

On this tile the coherence drops by 0.43 (VV) and 0.35 (VH) over flooded urban areas, against 0.10 and 0.04 over non-flooded areas.

Mean change per class over the 471 flooded-urban training tiles, from `check_band_order.py`:

| Class | VV intensity | VH intensity | VV coherence drop | VH coherence drop |
| --- | ---: | ---: | ---: | ---: |
| Non-flooded | +0.98 dB | +0.84 dB | 0.11 | 0.09 |
| Flooded open | −7.33 dB | −6.92 dB | 0.21 | 0.15 |
| Flooded urban | +1.70 dB | +0.70 dB | 0.35 | 0.30 |

Intensity change is post-event minus pre-event, and coherence drop is pre-event minus co-event. The intensity differences separate flooded open areas clearly. Within these tiles, flooded urban pixels differ from non-flooded pixels by less than 1 dB on average, while their coherence drop is about three times larger. This matches how the paper made the labels: flooded open areas from intensity change detection, and flooded urban areas from a coherence drop above 0.3 in built-up areas.

### Change per flood

```bash
python analyse_flood_differences.py
python analyse_flood_differences.py --split test
```

The script compares, flood by flood, each class with the non-flooded pixels in the same tiles, using the 690 training and validation tiles that hold flooded urban, or the test windows that do. It writes the class means and standard deviations to `results/temporal/flood_differences_<split>.csv` and plots every split it has numbers for.

![Difference of each class to the non-flooded pixels in the same tiles, per flood](results/temporal/flood_differences.png)

Flooded open areas get darker than the non-flooded pixels in all 15 floods, by 1.6 to 3.0 standard deviations in VV. For flooded urban areas the intensity change is small and its sign depends on the flood: over the 11 floods with at least 1,000 flooded-urban pixels, VV is higher in 9 and lower in 2 (−0.49 to +0.76 standard deviations), and VH is higher in 4 and lower in 7. The VV coherence drop is larger over flooded urban areas in all 11 floods, but by 0.17 to 3.85 standard deviations depending on the flood.

## Normalisation

```bash
python compute_normalisation.py
```

This writes `normalisation.json`: the mean and standard deviation of the eight bands and the four difference maps over the valid training pixels, and the class pixel counts. `prepare_input(image, differences)` in `temporal_features.py` appends the chosen difference maps, standardises every channel with these statistics, and then sets missing pixels to 0. Full output: [normalisation.log](results/dataset/normalisation.log).

## U-Net experiments

```bash
python train_unet.py --differences none --seed 0
```

| `--differences` | Input channels | Experiment |
| --- | ---: | --- |
| `none` | 8 | E1, reproduction baseline |
| `intensity` | 10 | E3 |
| `coherence` | 10 | Temporal ablation |
| `both` | 12 | Temporal ablation, not run |

The defaults follow the paper: 100 epochs, random 256 × 256 crops with flips and 90° rotations, batch size 12, Adam with learning rate 1e-5 and weight decay 1e-4, and weighted cross-entropy. The paper does not state the encoder or the class weights. We use a ResNet-34 encoder trained from scratch and the square root of the inverse class frequency as weights (1, 7.36 and 51.85 for non-flooded, flooded open and flooded urban); change them with `--encoder` and `--class-weights`. Each run writes `results/runs/<run>/history.csv` and keeps the checkpoint with the highest validation flooded-urban F1 in `checkpoints/<run>/best.pt`. One epoch with validation takes about 71 seconds on the RTX 4060 and about 2.7 minutes on an Apple M1 Max.

We chose the weights with three 20-epoch runs of the baseline (seed 0), by the best validation flooded-urban F1:

| Class weights | Non-flooded, flooded open, flooded urban | Best F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: |
| Inverse frequency | 0.34, 18.41, 912.91 | 0.025 | 0.013 | 0.958 |
| Square root | 1, 7.36, 51.85 | 0.306 | 0.225 | 0.474 |
| Fourth root | 1, 2.71, 7.2 | 0.002 | 0.002 | 0.003 |

The histories are in `results/runs/weights_inverse`, `weights_sqrt` and `weights_mild`.

```bash
python evaluate_unet.py checkpoints/unet_none_seed0/best.pt --split test
python summarise_results.py --split test
python plot_failures.py 20210727_Weihui_ID_10_30 --checkpoints checkpoints/unet_none_seed0/best.pt checkpoints/unet_intensity_seed0/best.pt
```

`evaluate_unet.py` writes the confusion matrix per flood event to `results/runs/<run>/test.json` and the flooded-urban hits, false alarms and misses per tile to `test_tiles.csv`. `summarise_results.py` reports the mean and standard deviation over seeds, the gain from the difference maps, and the interaction with any foundation-model runs saved in the same `test.json` format. `plot_failures.py` draws the predictions and errors of one or more checkpoints on a tile named in the tiles file. `./run_unet_experiments.sh` trains and evaluates all four inputs with seeds 0 to 2.

```bash
python choose_cutoff.py checkpoints/unet_none_seed0/last.pt
python evaluate_unet.py checkpoints/unet_none_seed0/last.pt --split test --cutoff
python summarise_results.py --split test --cutoff
./evaluate_runs.sh unet_none_seed0 terramind_none_seed0
```

`choose_cutoff.py` chooses a second decision rule on the validation tiles, for U-Net and TerraMind checkpoints: a pixel is flooded urban when that score is at least a cut-off above the best other class. A cut-off of 0 is the highest-class rule used in training. It prints the scores for cut-offs from -5 to 15, marks the one with the highest flooded-urban F1, and writes the confusion matrix of all 301 cut-offs from -10 to 20 to `results/runs/<run>/cutoff_<checkpoint>.json`.

With `--cutoff`, `evaluate_unet.py` and `evaluate_terramind.py` apply the cut-off chosen for that checkpoint and write `<split>_cutoff.json` and `<split>_cutoff_tiles.csv`. Without it, `last.pt` is written to `<split>_last.json`, so the best-epoch files are kept. `summarise_results.py` reads the three sets with no option, `--last` and `--cutoff`. `./evaluate_runs.sh` does every step for the named runs: `best.pt` and `last.pt` with the highest class and `last.pt` with its cut-off, on the validation tiles and the test frames.

Over three seeds the final checkpoint with its cut-off reaches a validation flooded-urban F1 of 0.444 for the baseline and 0.440 with intensity differences, against 0.290 and 0.316 for the best epoch with the highest class.

```bash
python analyse_tiles.py --split test
python bootstrap_results.py --split test
python plot_failures.py 20210727_Weihui_ID_22_56 --cutoff --checkpoints checkpoints/unet_none_seed0/last.pt checkpoints/terramind_none_seed0/last.pt
```

`analyse_tiles.py` compares the evaluated runs tile by tile: the flooded-urban hits, false alarms and misses per event, the share of false alarms in tiles without any flooded-urban label, and the tiles where two configurations differ most. It writes all tiles to `results/failures/tiles_<split>.csv`. `bootstrap_results.py` resamples squares of 4 × 4 tiles within each event and gives 95% intervals for the flooded-urban F1, the gain from the difference maps and the interaction. These intervals cover the choice of test area, not the training seed or the choice of events. Both scripts take `--last` and `--cutoff`. `plot_failures.py` accepts U-Net and TerraMind checkpoints, and with `--cutoff` it uses the cut-off chosen for each checkpoint. `summarise_results.py` reports every score as the mean over events and for all pixels together.

```bash
python train_unet.py --encoder-weights imagenet --seed 0
./evaluate_runs.sh unet_imagenet_none_seed0
```

`--encoder-weights imagenet` starts the U-Net encoder from ImageNet weights instead of from scratch. The run is saved as `unet_imagenet_<differences>_seed<seed>` and appears in the summaries as its own model. This provides an additional comparison to investigate whether pretraining contributes to TerraMind's performance advantage. However, the models also differ in architecture and input processing, so the experiment cannot isolate the effect of radar-specific pretraining.

## TerraMind experiments

```bash
./run_terramind_experiments.sh none 0
./run_terramind_experiments.sh intensity 0
./evaluate_runs.sh terramind_none_seed0 terramind_intensity_seed0
```

`train_terramind.py` trains E2 (`none`) and E4 (`intensity`). The pretrained TerraMind Tiny encoder stays frozen and reads the pre-event and the post-event intensity pair (VV, VH) separately, each normalised with TerraMind's own Sentinel-1 statistics. Its 16 × 16 token features are reduced from 192 to 32 channels and upsampled to the 256 × 256 crop. A small trainable branch reads the four coherence bands at full resolution, plus the two intensity differences in E4. The projected pre-event and post-event features are concatenated with the auxiliary features and passed through a three-layer convolutional decoder to predict the three segmentation classes. The projection layers, auxiliary branch, and decoder are trained, while the pretrained TerraMind encoder remains frozen. `./run_terramind_experiments.sh coherence 0` gives the branch the two coherence-difference maps instead, and `both` gives it all four maps.

`run_terramind_experiments.sh` trains one run for 100 epochs with batch size 12, learning rate 1e-4 and the same class weights as the U-Net, which takes about 3 hours on the RTX 4060. Validation and test tiles are scored as four 256 × 256 windows each. The results use the same files as the U-Net runs, so the summaries compare both models and report the interaction.

### Pretraining control

```bash
for seed in 0 1 2; do ./run_terramind_experiments.sh none $seed random && ./evaluate_runs.sh terramind_random_none_seed$seed; done
```

The trainable part of the TerraMind model has 0.12 million parameters, against 24.5 million in the U-Net, so its lead could come from the smaller model as well as from the pretraining. `random` trains the same model with a randomly initialised encoder that stays frozen, so only the pretraining differs from E2. The runs are saved as `terramind_random_none_seed<seed>`, and `summarise_results.py` and `bootstrap_results.py` split TerraMind's lead over the U-Net into the lead of this control over the U-Net and the lead of the pretrained encoder over the random one.

## U-Net smoke test

`smoke_unet.py` checks that U-Net can load a real training tile and its mask, compute a loss, and update its weights. Each run repeats training on one eight-channel, 256 × 256 center crop.

### LIACS environment

The GPU tests used Python 3.11.3, PyTorch 2.1.2, TorchVision 0.16.0, NumPy 1.25.1, Rasterio 1.4.4, and `segmentation-models-pytorch` 0.6.0. The LIACS environment used `affine==2.4.0` to resolve a compatibility error during the image–mask alignment check.

### Run the test

From the repository root in the LIACS CUDA environment:

```bash
python smoke_unet.py --device cuda --steps 10
```

The command uses the first tile listed in `data/urban_sar_floods/Train_dataset.txt`. Use `--index` to select another tile from the manifest.

Add `--differences` to train on the ten-channel input that includes the two intensity-difference maps:

```bash
python smoke_unet.py --device cuda --steps 10 --differences
```

Use `--differences coherence` for the two coherence-difference maps instead, or `--differences both` for all four maps (twelve channels). Pixels without SAR data are left out of the loss.

For the urban-flood run, we used a separate local folder containing one SAR tile, its matching mask, and a one-line `Train_dataset.txt`. With that folder set up, run:

```bash
python smoke_unet.py --data-root data/smoke_flooded --device cuda --steps 10
```

### LIACS results

Both runs used an NVIDIA GeForce RTX 4060 and completed all 10 training steps.

| Training crop | Urban-flood pixels | Loss, step 1 → 10 | Mean step time | Peak allocated CUDA memory |
| --- | ---: | ---: | ---: | ---: |
| Non-flooded | 0 | 0.9428 → 0.2489 | 12 ms | 283 MiB |
| Contains urban flooding | 396 | 0.9430 → 0.2516 | 12 ms | 283 MiB |

The mean step time excludes the first three warm-up steps and measures training with the crop already on the GPU. The loss is calculated across the whole crop. The smoke test verifies that the model can complete training steps on real SAR data. The subsequent full experiments evaluate class-specific segmentation performance on validation data and held-out flood events.

- [Non-flooded crop log](results/smoke/unet_256_10steps.log)
- [Urban-flood crop log](results/smoke/unet_flooded_256_10steps.log)

## TerraMind Tiny smoke test on LIACS

Run from the repository root in the TerraMind CUDA environment. The smoke test uses `data/smoke_flooded` by default, with the same one-tile layout described above.

```bash
HF_HUB_CACHE="$PWD/data/.hf-cache" python smoke_terramind.py forward
HF_HUB_CACHE="$PWD/data/.hf-cache" python smoke_terramind.py head-step
```

After the dataset loader update, we reran `head-step` on the RTX 4060. The frozen TerraMind Tiny encoder used the post-event VV/VH pair from a clean 256 × 256 crop containing 396 urban-flood pixels. The three-class segmentation head updated its weights after one training step. The loss was **0.6777**, the step took **0.195 s including startup**, and peak allocated GPU memory was **35 MiB**.

This verifies compatibility with the updated loader on a clean crop. The subsequent full training and evaluation pipeline incorporates both temporal intensity inputs and all four coherence bands, with explicit intensity differences added in E4.

- [Original TerraMind forward pass](results/smoke/terramind_tiny_forward.log)
- [Original TerraMind training step](results/smoke/terramind_tiny_head_step.log)
- [TerraMind training step with the updated loader](results/smoke/terramind_updated_loader.log)

## Team

- Beyza Celep
- Elena Martellucci
