# Pirania-FLS

Code and trained models for the paper:

> **Recognition of Mine Type and Approach Direction in Forward-Looking Sonar Imagery: Experiments on Real Data and Implications for the Design of AI-Based Autonomy**
> Jan Brzozowski, Piotr Kaliński, Andrzej Kaliński, Tomasz Sauer, Andrzej Chybicki

The repository contains the scripts used for data preparation, training and
evaluation of the compact CNN family for forward-looking sonar (FLS) imagery,
the checkpoints of the 16 full-frame (FF) models reported in the paper. The final
image datasets (training/validation/test splits) and manifests used in the
experiments are hosted on SharePoint (see [Data](#data)). The raw sonar
recordings are **not** included in this repository.

## Repository layout

```
pyproject.toml, uv.lock      Python dependencies
scripts/
  oculus2avi.py              convert raw .oculus recordings to .avi
  csv_generator.py           build the base video metadata CSV
  sample.py                  trim/resample annotated videos in place
  make_improved_dataset.py   extract image frames + background class and build train/val/test manifests
  train_final_v2.py          train the compact CNN family (nano/micro/base/large)
  analyze_frame_positions.py run test inference and analyse failure position inside the annotated window
  check_background_overfit.py background-source overtraining check
  compute_imp_metrics.py     compute paper metrics/tables from the saved predictions
data/                        (not in the repository; download from SharePoint)
  dataset_<freq>MHz_<height>m_imp.zip       final train/val/test images for each condition
  dataset_<freq>Mhz_<height>m_imp.csv       manifests (split, class, label, relative image_path)
models/
  results_pareto_imp/
    dataset_<freq>Mhz_<height>m_imp/
      <nano|micro|base|large>/best.pth
      pareto_results.csv
```

Plot-only scripts used to draw figures for the article (e.g. `make_figs_imp.py`)
are intentionally **not** included.

## Data

The final datasets used for training, validation and testing (image archives and
CSV manifests) are hosted on SharePoint and are **not** stored in this
repository because of their size:

<https://pgedupl-my.sharepoint.com/:f:/r/personal/s212033_student_pg_edu_pl/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fs212033%5Fstudent%5Fpg%5Fedu%5Fpl%2FDocuments%2FPirania%2DFLS&share=cgrxVwfrfwxDSZ9qHKpnUy%2D9EgUCp0QFkIicJB%5FqjLEcHy5uaw>

Download the four archives and the four CSV manifests into `data/` in the
repository root, then unzip the archives:

```bash
mkdir -p data
# copy dataset_*_imp.zip and dataset_*_imp.csv from SharePoint into data/
for z in data/dataset_*_imp.zip; do unzip "$z" -d data/; done
```

This creates `data/dataset_<freq>MHz_<height>m_imp/{train,val,test}/...`. The CSV
manifests already contain the split (`train`/`val`/`test`), class and label for
every image, and their `image_path` column refers to these extracted folders
with paths relative to the repository root. Run all commands below from the
repository root, and pass `--manifest-dir data` to the evaluation scripts.

| Archive | Images | Manifest |
|---|---:|---|
| `dataset_1.2MHz_1.5m_imp.zip` | 5500 | `dataset_1.2Mhz_1.5m_imp.csv` |
| `dataset_1.2MHz_2.5m_imp.zip` | 5750 | `dataset_1.2Mhz_2.5m_imp.csv` |
| `dataset_2.1MHz_1.5m_imp.zip` | 5750 | `dataset_2.1Mhz_1.5m_imp.csv` |
| `dataset_2.1MHz_2.5m_imp.zip` | 5750 | `dataset_2.1Mhz_2.5m_imp.csv` |

The manifests are also the input to training (`--csv data/<manifest>.csv`).

## Requirements

- Python 3.12+
- Dependencies listed in `pyproject.toml` (`torch`, `torchvision`, `matplotlib`,
  `scikit-learn`, `scikit-image`, `oculus-python`, ...); the scripts also import
  `opencv-python` (`cv2`), `pandas` and `numpy`
- For converting `.oculus` files: the `bps_oculus_io` tool (invoked via `uv run`
  in `oculus2avi.py`)
- A CUDA GPU is recommended for training; evaluation also runs on CPU.

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
# run the scripts from the repository root, e.g.:
uv run python scripts/train_final_v2.py --help
```

## Data preparation

The original recordings are assumed to be available locally. Paths in the
scripts are relative to the working directory unless stated otherwise.

### 1. Convert Oculus recordings to AVI

```bash
python scripts/oculus2avi.py /path/to/oculus_files /path/to/avi_files
```

### 2. Build the video metadata CSV

Edit `DATA_DIR` in `scripts/csv_generator.py` to point to the directory with the
converted AVI files (it originally used a Windows path), then run:

```bash
python scripts/csv_generator.py   # writes dataset.csv
```

The script parses frequency, height and object/angle from file names and writes
columns `filepath`, `filename`, `object`, `angle`, `frequency_mhz`, `height_m`,
`num_frames`, `width`, `height_px`, `class_name`, `label`.

### 3. Annotate object visibility

For every recording, add `start` and `end` columns (seconds) delimiting the
interval in which the object is visible. Recordings in which the object never
appears are marked with `start = end = 0`; they are dropped automatically by
the dataset builder. Save the result as a *trimmed* CSV, e.g.
`dataset_1.2Mhz_1.5m_trimmed.csv`.

If the videos need to be trimmed/resampled to a uniform frame count (in place,
**destructive**):

```bash
python scripts/sample.py --csv dataset_1.2Mhz_1.5m_trimmed.csv
```

### 4. Build the image dataset and manifests

`make_improved_dataset.py` samples 250 frames per object class (150/50/50
train/val/test), adds a `background` class of 2500 frames sampled from outside
all annotated windows (`f < 0.75 * start` or `f > 1.25 * end`) split
1500/500/500, and writes the image folders plus the manifest CSV. Run it once
per condition, for example:

```bash
# 1.2 MHz, 1.5 m
python scripts/make_improved_dataset.py \
  --csv dataset_1.2Mhz_1.5m_trimmed.csv \
  --out-dir dataset_1.2MHz_1.5m_imp \
  --out-csv dataset_1.2Mhz_1.5m_imp.csv \
  --alt 1.5 --seed 42

# repeat with --alt 2.5 for 1.2 MHz / 2.5 m and the corresponding CSVs for 2.1 MHz
```

Expected manifests are named after the configuration and must lie in the same
directory (or be passed via `--manifest-dir`) when running the evaluation
scripts:

- `dataset_1.2Mhz_1.5m_imp.csv`
- `dataset_1.2Mhz_2.5m_imp.csv`
- `dataset_2.1Mhz_1.5m_imp.csv`
- `dataset_2.1Mhz_2.5m_imp.csv`

## Training

The paper models are the four channel-width variants of `CompactModernSonarCNN`
(`nano`, `micro`, `base`, `large`) defined in `scripts/train_final_v2.py`. For each
condition run:

```bash
python scripts/train_final_v2.py \
  --csv data/dataset_1.2Mhz_1.5m_imp.csv \
  --models nano,micro,base,large \
  --epochs 1000 --batch-size 32 --lr 1e-4 --img-size 224 \
  --out-root results_pareto_imp
```

This writes `results_pareto_imp/<manifest_stem>/<model>/best.pth` and
`pareto_results.csv`. Hyperparameters match the paper: input 224x224 greyscale
normalised with mean 0.5 / std 0.5, RandomAffine augmentation (rotation +/-3 deg,
translation 0.02), cross-entropy with label smoothing 0.1, AdamW
(weight decay 1e-2), 3 warm-up epochs + cosine decay, gradient clipping at
norm 2.0, and selection of the best checkpoint by validation accuracy.

## Evaluation

All evaluation commands below assume the datasets are unzipped into `data/`,
the manifests are in `data/`, and the checkpoints are in
`models/results_pareto_imp`. Adjust `--manifest-dir` / `--results-dir` as
needed.

### Per-frame predictions and positional analysis

Runs inference for every config/model and exports per-frame test predictions to
`frame_position_plots_imp/predictions/<config>/<model>.csv`:

```bash
python scripts/analyze_frame_positions.py \
  --results-dir models/results_pareto_imp \
  --manifest-dir data \
  --out-dir frame_position_plots_imp
```

### Background-source overtraining check

Reuses the predictions written above (or runs inference if they are missing):

```bash
python scripts/check_background_overfit.py \
  --results-dir models/results_pareto_imp \
  --manifest-dir data \
  --pred-dir frame_position_plots_imp/predictions \
  --out-dir background_overfit
```

### Paper metrics and tables

`compute_imp_metrics.py` reads `frame_position_plots_imp/predictions` and writes
CSV tables into `docs/imp_metrics` (accuracy, per-class recall, position,
error taxonomy and recurring object-to-object confusions):

```bash
python scripts/compute_imp_metrics.py
```

## Trained models

`models/results_pareto_imp/` contains all 16 full-frame checkpoints
(4 conditions x 4 widths, `best.pth`), plus the per-condition `pareto_results.csv`
with parameter counts and accuracies. The four conditions are:

| Directory | Frequency | Height |
|---|---|---|
| `dataset_1.2Mhz_1.5m_imp` | 1.2 MHz | 1.5 m |
| `dataset_1.2Mhz_2.5m_imp` | 1.2 MHz | 2.5 m |
| `dataset_2.1Mhz_1.5m_imp` | 2.1 MHz | 1.5 m |
| `dataset_2.1Mhz_2.5m_imp` | 2.1 MHz | 2.5 m |

Each checkpoint is a `state_dict` for `CompactModernSonarCNN` from
`scripts/train_final_v2.py` with the width tuple selected by model name
(`nano` 8/16/24/32, `micro` 12/24/48/80, `base` 16/32/64/128,
`large` 32/64/128/256) and `num_classes` taken from the manifest.
