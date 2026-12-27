# UrbanSARFloods — Temporal Change & Foundation Models

Urban Computing | Group 15

## Project overview

We investigate urban flood segmentation using Sentinel-1 SAR imagery. We compare a conventional U-Net and a pretrained SAR-capable foundation model, each with and without explicit temporal-change features. We evaluate performance on held-out flood events. A control with a randomly initialised encoder separates the foundation model's pretraining from its architecture.

## Results

Flooded-urban F1 on the three held-out test floods, as the mean over the floods, with the mean ± standard deviation over three seeds:

| Model and input | Best epoch, highest class | Final epoch, chosen cut-off |
| --- | ---: | ---: |
| U-Net | 0.272 ± 0.044 | 0.280 ± 0.014 |
| U-Net + intensity differences | 0.239 ± 0.015 | 0.241 ± 0.043 |
| U-Net + coherence differences | 0.239 ± 0.039 | 0.251 ± 0.021 |
| TerraMind, random encoder | 0.221 ± 0.062 | 0.262 ± 0.030 |
| TerraMind | 0.393 ± 0.033 | 0.436 ± 0.024 |
| TerraMind + intensity differences | 0.414 ± 0.060 | 0.425 ± 0.031 |
| TerraMind + coherence differences | 0.400 ± 0.055 | 0.421 ± 0.012 |

With the original bands, TerraMind is ahead of the U-Net by 0.12 to 0.16, and every TerraMind run beats every U-Net run. With a random encoder the same model is no better than the U-Net, so the lead comes from the pretraining. The difference maps change the flooded-urban F1 by −0.04 to +0.02, so they give no gain in either model. The interaction is 0.053 ± 0.048 for intensity differences with the highest class and 0.028 ± 0.035 with the cut-off, which is about one standard error from zero. `python -m analysis.summarise_results --split test` prints these tables from the files in `results/runs`, and `--cutoff` gives the second column.

### Uncertainty

```bash
python -m analysis.bootstrap_results --split test
python -m analysis.bootstrap_results --split test --cutoff
```

These tables give every score and difference per test flood and over the floods with two kinds of uncertainty: the standard deviation over the three seeds (the standard error for differences), and a 95% interval from resampling squares of 4 × 4 test tiles within each flood. They are written to `results/uncertainty/<split>.csv`. Neither covers the choice of the three floods.

TerraMind's lead over the U-Net is clear under both: 0.121 ± 0.032 [0.05, 0.15] with the best epoch and 0.156 ± 0.016 [0.06, 0.20] with the cut-off. Per flood it holds on Weihui and Nova Kakhovka, but not on Jubba. The interaction for intensity differences stays above zero over test areas ([0.03, 0.09] and [0.01, 0.05]), but it is only about one standard error from zero over seeds, so it depends on the training seed. Nova Kakhovka is the least certain flood, because four fifths of its flooded-urban pixels lie in five neighbouring tiles: TerraMind's 0.454 there has an interval of 0.05 to 0.52.

### Comparison with the paper

```bash
python -m analysis.compare_with_paper
python -m analysis.compare_with_paper --cutoff
```

![Flooded-urban F1 per test flood, the paper's 18 runs against ours](results/paper/comparison_test.png)

The paper trained nine architectures, each from scratch and with ImageNet weights, and `results/paper/published_scores.csv` holds their scores from its Tables 3 to 6. None of these 18 runs scored above 0.10 on Weihui or 0.05 on Nova Kakhovka. With the best epoch and the highest class, our U-Net reaches 0.18 and 0.20 there, TerraMind 0.27 and 0.45, and the random encoder 0.25 and 0.06. On Jubba our U-Net and TerraMind score 0.44 and 0.45, below the paper's U-Net from scratch (0.50) but within our intervals. The paper also scored the entire test frames, but it does not give its class weights, encoder or checkpoint choice, so the comparison is indicative.

### Where the models fail

```bash
python -m analysis.map_failures
python -m analysis.map_failures --cutoff
```

![Flooded-urban pixels per test tile: the labels, and the false alarms and misses of the U-Net, the random encoder and TerraMind](results/failures/map_test.png)

Each cell is one test tile, averaged over the three seeds. TerraMind's false alarms lie closer to real flooded urban: 27% of them fall in tiles without any flooded urban in the labels, against 40% for the U-Net and 72% for the random encoder, and 14% against 45% and 46% with the cut-off, such as the false alarms in the north-east of Nova Kakhovka, far from the flood. TerraMind also misses less in Nova Kakhovka: 19,112 of its 47,506 flooded-urban pixels, against 34,850 for the U-Net. With the cut-off, TerraMind makes more false alarms in total (84,727 against 58,910) but finds twice as many flooded-urban pixels (60,367 against 28,286). `--differences intensity` maps the runs with intensity differences.

## Report

`python -m analysis.make_report_figures` draws the two figures of the report into `report/figures` and prints the rows of its two result tables, after `analysis.bootstrap_results` has run with and without `--cutoff`.

## Repository layout

| Folder | Contents |
| --- | --- |
| `floodseg/` | Code that the scripts share: loading the tiles, the difference maps and the normalisation (`data.py`), the scores and the cut-off rule (`evaluation.py`), the U-Net and loading trained models (`models.py`), and TerraMind (`terramind.py`), with `empty_tiles.txt` and `normalisation.json` |
| `preprocessing/` | Checks of the dataset, the normalisation statistics, the temporal example plot and the list of flooded-urban training tiles |
| `experiments/` | Training, evaluation and the cut-off search, with the shell scripts that run them |
| `analysis/` | The result summaries, uncertainty, the paper comparison, failure maps, change per flood and the report figures |
| `results/` | Each run's configuration, training history, scores and per-tile counts in `results/runs/<run>/`, and the outputs of the checks and analyses |

Run all commands from the repository root: `python -m experiments.train_unet` runs `experiments/train_unet.py`.

## Setup

Use Python 3.11 or newer. The data loader was tested with Python 3.11.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `python3` points to a version older than 3.11, use the command for your newer installation, such as `python3.12`, when creating the environment. This environment runs the U-Net, the data checks and the analyses. TerraMind needs TerraTorch with PyTorch 2.8.0, in a second environment:

```bash
python3 -m venv .venv-terramind
source .venv-terramind/bin/activate
python -m pip install -r requirements-terramind.txt
```

On the LIACS workstation (NVIDIA RTX 4060, 8 GB), the U-Net environment had Python 3.11.3, PyTorch 2.1.2, TorchVision 0.16.0, NumPy 1.25.1 and `segmentation-models-pytorch` 0.6.0, and the TerraMind environment PyTorch 2.8.0, TorchVision 0.23.0 and TerraTorch 1.2.5, both with Rasterio 1.4.4 and `affine` 2.4.0. The control runs used `requirements-terramind.txt` on an Apple M1 Max.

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

For the test set, download the four folders in `testing_case_orig/` from the same Hugging Face page into `data/urban_sar_floods_test/`, one folder per frame. Each holds one full-frame `_SAR.tif` and `_GT.tif`, about 31 GB together. `UrbanSARFloodsTest` in `floodseg/data.py` reads them as 512 × 512 windows with the same labels as the training loader.

## Check the loader

Run this from the repository root to load one tile from each split:

```bash
python - <<'PY'
from floodseg.data import UrbanSARFloods

for split in ("train", "val"):
    dataset = UrbanSARFloods("data/urban_sar_floods", split)
    image, mask = dataset[0]
    print(f"{split}: {len(dataset)} tiles")
    print(f"  Image: {image.shape}, {image.dtype}")
    print(f"  Mask:  {mask.shape}, {mask.dtype}")
PY
```

Each sample returns the original eight SAR bands as a `float32` array of shape `(8, 512, 512)` and an `int64` mask of shape `(512, 512)`. Mask labels are `0` for non-flooded, `1` for flooded open area, `2` for flooded urban area, and `255` for pixels without SAR data. The loader preserves the original SAR values for computing intensity differences before normalisation.

## Missing pixels

```bash
python -m preprocessing.check_missing_pixels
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

A pixel is missing when any of its eight bands is NaN. The loader keeps these tiles instead of skipping them: the image keeps its NaN values, and the mask has the label `IGNORE_LABEL` (255) at those pixels, which is passed to the loss as `ignore_index`. Compute the difference maps first, then replace the remaining NaN values before the image enters the model. The 54 tiles without any valid pixel are listed in `floodseg/empty_tiles.txt` and left out, so the loader returns 4,460 training and 1,957 validation tiles. Full output: [missing_pixels_check.log](results/dataset/missing_pixels_check.log).

## Band order

```bash
python -m preprocessing.check_band_order --tiles 1000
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

`add_intensity_differences` in `floodseg/data.py` appends two maps to the eight original bands: post-event minus pre-event intensity for VV, then for VH. Both are computed on the original dB values, before normalisation, so each map is the log-ratio of the two intensities. The result has ten channels and keeps the original band order.

```python
from floodseg.data import UrbanSARFloods, add_intensity_differences

image, mask = UrbanSARFloods("data/urban_sar_floods", "train")[0]
image = add_intensity_differences(image)  # shape (10, 512, 512)
```

`add_coherence_differences` does the same for coherence: pre-event minus co-event for VV, then for VH, so a drop in coherence is positive. `add_all_differences` appends all four maps, which gives twelve channels. Missing pixels stay NaN in every map.

To plot the pre-event, post-event and difference images of one tile beside its mask (this needs matplotlib, which is in `requirements.txt`):

```bash
python -m preprocessing.plot_temporal_example data/urban_sar_floods/03_FU/SAR/20230805_Hebei_1_ID_18_23_SAR.tif data/urban_sar_floods/03_FU/GT/20230805_Hebei_1_ID_18_23_GT.tif
```

![Pre-event, post-event and difference intensity for one training tile](results/temporal/20230805_Hebei_1_ID_18_23.png)

The example is a training tile without NaN pixels that contains both flood classes. Flooded open areas turn dark after the event and appear blue in the difference maps. The flooded urban areas become brighter in VV.

Add `--coherence` to plot the pre-event and co-event coherence and their difference instead:

![Pre-event, co-event and difference coherence for the same tile](results/temporal/20230805_Hebei_1_ID_18_23_coherence.png)

On this tile the coherence drops by 0.43 (VV) and 0.35 (VH) over flooded urban areas, against 0.10 and 0.04 over non-flooded areas.

Mean change per class over the 471 flooded-urban training tiles, from `preprocessing/check_band_order.py`:

| Class | VV intensity | VH intensity | VV coherence drop | VH coherence drop |
| --- | ---: | ---: | ---: | ---: |
| Non-flooded | +0.98 dB | +0.84 dB | 0.11 | 0.09 |
| Flooded open | −7.33 dB | −6.92 dB | 0.21 | 0.15 |
| Flooded urban | +1.70 dB | +0.70 dB | 0.35 | 0.30 |

Intensity change is post-event minus pre-event, and coherence drop is pre-event minus co-event. The intensity differences separate flooded open areas clearly. Within these tiles, flooded urban pixels differ from non-flooded pixels by less than 1 dB on average, while their coherence drop is about three times larger. This matches how the paper made the labels: flooded open areas from intensity change detection, and flooded urban areas from a coherence drop above 0.3 in built-up areas.

### Change per flood

```bash
python -m analysis.analyse_flood_differences
python -m analysis.analyse_flood_differences --split test
```

The script compares, flood by flood, each class with the non-flooded pixels in the same tiles, using the 690 training and validation tiles that hold flooded urban, or the test windows that do. It writes the class means and standard deviations to `results/temporal/flood_differences_<split>.csv` and plots every split it has numbers for.

![Difference of each class to the non-flooded pixels in the same tiles, per flood](results/temporal/flood_differences.png)

Flooded open areas get darker than the non-flooded pixels in all 15 floods, by 1.6 to 3.0 standard deviations in VV. For flooded urban areas the intensity change is small and its sign depends on the flood: over the 11 floods with at least 1,000 flooded-urban pixels, VV is higher in 9 and lower in 2 (−0.49 to +0.76 standard deviations), and VH is higher in 4 and lower in 7. The VV coherence drop is larger over flooded urban areas in all 11 floods, but by 0.17 to 3.85 standard deviations depending on the flood. The three test floods show the same pattern: a VV intensity change of −0.20 to +0.27 standard deviations, and a larger VV coherence drop in all three, by 1.56 to 5.19.

## Normalisation

```bash
python -m preprocessing.compute_normalisation
```

This writes `floodseg/normalisation.json`: the mean and standard deviation of the eight bands and the four difference maps over the valid training pixels, and the class pixel counts. `prepare_input(image, differences)` in `floodseg/data.py` appends the chosen difference maps, standardises every channel with these statistics, and then sets missing pixels to 0. Full output: [normalisation.log](results/dataset/normalisation.log).

## U-Net experiments

```bash
python -m experiments.train_unet --differences none --seed 0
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
python -m experiments.evaluate checkpoints/unet_none_seed0/best.pt --split test
python -m analysis.summarise_results --split test
```

`experiments/evaluate.py` reads the model type from the checkpoint, so it scores U-Net and TerraMind runs alike. It writes the confusion matrix per flood event to `results/runs/<run>/test.json` and the flooded-urban hits, false alarms and misses per tile to `test_tiles.csv`. `analysis/summarise_results.py` reports the mean and standard deviation over seeds, the gain from the difference maps, and the interaction with any foundation-model runs saved in the same `test.json` format. `./experiments/run_unet_experiments.sh` trains and evaluates the three inputs with seeds 0 to 2.

```bash
python -m experiments.choose_cutoff checkpoints/unet_none_seed0/last.pt
python -m experiments.evaluate checkpoints/unet_none_seed0/last.pt --split test --cutoff
python -m analysis.summarise_results --split test --cutoff
./experiments/evaluate_runs.sh unet_none_seed0 terramind_none_seed0
```

`experiments/choose_cutoff.py` chooses a second decision rule on the validation tiles, for U-Net and TerraMind checkpoints: a pixel is flooded urban when that score is at least a cut-off above the best other class. A cut-off of 0 is the highest-class rule used in training. It prints the scores for cut-offs from -5 to 15, marks the one with the highest flooded-urban F1, and writes the confusion matrix of all 301 cut-offs from -10 to 20 to `results/runs/<run>/cutoff_<checkpoint>.json`.

With `--cutoff`, `experiments/evaluate.py` applies the cut-off chosen for that checkpoint and writes `<split>_cutoff.json` and `<split>_cutoff_tiles.csv`. Without it, `last.pt` is written to `<split>_last.json`, so the best-epoch files are kept. `analysis/summarise_results.py` reads the three sets with no option, `--last` and `--cutoff`. `./experiments/evaluate_runs.sh` does every step for the named runs: `best.pt` and `last.pt` with the highest class and `last.pt` with its cut-off, on the validation tiles and the test frames.

Over three seeds and all validation pixels together, the final checkpoint with its cut-off reaches a flooded-urban F1 of 0.444 for the baseline and 0.440 with intensity differences, against 0.290 and 0.316 for the best epoch with the highest class.

```bash
python -m analysis.analyse_tiles --split test
python -m analysis.bootstrap_results --split test
```

`analysis/analyse_tiles.py` compares the evaluated runs tile by tile: the flooded-urban hits, false alarms and misses per event, the share of false alarms in tiles without any flooded-urban label, and the tiles where two configurations differ most. It writes all tiles to `results/failures/tiles_<split>.csv`. `analysis/bootstrap_results.py` resamples squares of 4 × 4 tiles within each event and gives 95% intervals for the flooded-urban F1, the gain from the difference maps and the interaction, per event and over the events, next to the spread over seeds. These intervals cover the choice of test area, not the training seed or the choice of events. Both scripts take `--last` and `--cutoff`. `analysis/summarise_results.py` reports every score as the mean over events and for all pixels together.

## TerraMind experiments

```bash
./experiments/run_terramind_experiments.sh none 0
./experiments/run_terramind_experiments.sh intensity 0
./experiments/evaluate_runs.sh terramind_none_seed0 terramind_intensity_seed0
```

`experiments/train_terramind.py` trains E2 (`none`) and E4 (`intensity`). The pretrained TerraMind Tiny encoder stays frozen and reads the pre-event and the post-event intensity pair (VV, VH) separately, each normalised with TerraMind's own Sentinel-1 statistics. Its 16 × 16 token features are reduced from 192 to 32 channels and upsampled to the 256 × 256 crop. A small trainable branch reads the four coherence bands at full resolution, plus the two intensity differences in E4. The projected pre-event and post-event features are concatenated with the auxiliary features and passed through a three-layer convolutional decoder to predict the three segmentation classes. The projection layers, auxiliary branch, and decoder are trained, while the pretrained TerraMind encoder remains frozen. `./experiments/run_terramind_experiments.sh coherence 0` gives the branch the two coherence-difference maps instead, and `both` gives it all four maps.

`experiments/run_terramind_experiments.sh` trains one run for 100 epochs with batch size 12, learning rate 1e-4 and the same class weights as the U-Net, which takes about 3 hours on the RTX 4060. `--fu-fraction` in `experiments/train_terramind.py` oversamples training tiles that contain flooded urban, listed by `preprocessing/generate_fu_indices.py`; it is off in all reported runs. Validation and test tiles are scored as four 256 × 256 windows each. The results use the same files as the U-Net runs, so the summaries compare both models and report the interaction. Without CUDA, training and evaluation use the Apple GPU (MPS). `experiments/choose_cutoff.py` counts on the CPU, because the macOS GPU watchdog can abort a long MPS job and corrupt the counts without stopping the script.

### Pretraining control

```bash
for seed in 0 1 2; do ./experiments/run_terramind_experiments.sh none $seed random && ./experiments/evaluate_runs.sh terramind_random_none_seed$seed; done
```

The trainable part of the TerraMind model has 0.12 million parameters, against 24.5 million in the U-Net, so its lead could come from the smaller model as well as from the pretraining. `random` trains the same model with a randomly initialised encoder that stays frozen, so only the pretraining differs from E2. The runs are saved as `terramind_random_none_seed<seed>`, and `analysis/summarise_results.py` and `analysis/bootstrap_results.py` split TerraMind's lead over the U-Net into the lead of this control over the U-Net and the lead of the pretrained encoder over the random one.

We trained the three control runs on an Apple M1 Max, at about 3.6 hours per run. The control is no better than the U-Net: −0.051 ± 0.044 [−0.09, 0.00] with the best epoch and −0.017 ± 0.019 [−0.06, 0.02] with the cut-off, while the pretrained encoder leads the random one by 0.172 ± 0.041 [0.06, 0.21] and 0.174 ± 0.022 [0.11, 0.23]. The gain from pretraining is largest on Nova Kakhovka (0.40) and smallest on Weihui (0.03). From the validation tiles to the test floods, the pooled flooded-urban F1 falls by 5% for TerraMind, 36% for the U-Net and 46% for the control, so the pretraining helps most on new floods.

## References

- Zhao, Xiong and Zhu (2024). [UrbanSARFloods: Sentinel-1 SLC-Based Benchmark Dataset for Urban and Open-Area Flood Mapping](https://doi.org/10.1109/CVPRW63382.2024.00047). CVPR Workshops. This is "the paper" in this README.
- Jakubik et al. (2025). TerraMind: Large-Scale Generative Multimodality for Earth Observation. ICCV.

## Team

- Beyza Celep
- Elena Martellucci
