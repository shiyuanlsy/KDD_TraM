# TraM

This repository contains the core code for training and evaluating the multimodal water-quality model described in the submission.

## Files

- `train_basin.py`: command-line entry point for training and evaluation.
- `model_basin.py`: CNN/U-Net spatial encoders, temporal aggregation, spatial
  attention, and salinity prediction models.
- `train_basin_utils.py`: training loop, metrics, checkpointing, evaluation,
  logging, and output utilities.
- `data_basin.py`: basin time-series and gridded-data loading, normalization,
  sequence construction, and PyTorch data loaders.

## Requirements

The core code requires Python 3.10 or later and the following packages:

```text
torch
numpy
pandas
matplotlib
```

Install them with:

```bash
python -m pip install torch numpy pandas matplotlib
```


## Data layout

The code expects a basin time-series file and one directory of preprocessed
CONUS404 arrays. The data are not included in this repository.

The basin time series can be supplied as either one NPZ file or a directory of
per-basin CSV files.

The NPZ file must contain:

```text
x_trn, x_tst
y_obs_trn, y_obs_tst
y_sim_trn, y_sim_tst
segment_ids
train_dates, test_dates
```

The feature arrays have shape `(number_of_basins, time, number_of_features)`.
Target arrays have shape `(number_of_basins, time)`.

For the CSV format, each basin has one file containing:

```text
date, segment_id, split, y_obs, y_sim, feat_*
```

Each spatial directory uses the following layout:

```text
<conus404_dir>/
  basin<ID>/
    conus.npy
    mask.npy
    meta.json
```

`conus.npy` has shape `(variables, time, height, width)`. The metadata file
contains at least `date_start`, `n_days`, and `conus_var_names`.

Optional DEM and NLCD inputs use the same per-basin structure:

```text
<dem_dir>/basin<ID>/{dem.npy,mask.npy,meta.json}
<nlcd_dir>/basin<ID>/{nlcd.npy,mask.npy,meta.json}
```

All spatial arrays are expected to be north-at-top.

## Example

The following command trains the direct-history CNN model using an NPZ basin
file and preprocessed CONUS404 inputs:

```bash
python train_basin.py \
  --basin_data_format npz \
  --basin_data_file /path/to/basin_timeseries.npz \
  --conus404_dir /path/to/conus404_npy \
  --conus404_vars T2,PREC_ACC_NC,SNOW_ACC_NC \
  --spatial_encoder cnn \
  --conus_history_mechanism direct \
  --epochs 100 \
  --batch_size 16 \
  --seq_length 180 \
  --seed 21 \
  --disable_auto_gamma_notebooks \
  --results_root results/example
```

Run `python train_basin.py --help` for the complete list of options, including
scaled-gamma history, DEM, NLCD, and pattern-mediated attention.

Outputs are written below `--results_root` and include model checkpoints,
training curves, run metadata, predictions, metrics, and optional attention
diagnostics.

## Reproducibility notes

- Random seeds are applied to Python, NumPy, and PyTorch.
- Basin and CONUS404 normalization statistics are computed from training data.
- Only complete, non-overlapping sequences of length `--seq_length` are used;
  trailing days that do not fill a complete sequence are omitted.
- Large attention and per-cell gamma exports can be disabled with
  `--no_save_attention` and `--no_gamma_per_cell`.
