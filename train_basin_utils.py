"""
Shared utilities for basin-level salinity training scripts.

Contains the common training/eval/IO infrastructure used by both:
- train_basin.py            (multi-modal entry point)
- train_basin_baseline.py   (simple_lstm baseline entry point)

Code here is model-type agnostic: helper utilities, metrics, the train_model
and test_model loops, plotting, CSV writers, and scaled-gamma diagnostics.
"""

import os
import sys
import json
import random
import shutil
import subprocess
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt

from data_basin import get_basin_dataloaders

from torch import cuda
device = 'cuda:0' if cuda.is_available() else 'cpu'

PATTERN_NAMES = ("dilution", "enrichment", "chemostasis")


class Tee:
    """Redirect stdout to both terminal and file with timestamps"""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w')

    def write(self, message):
        if message.strip():
            timestamp = datetime.now().strftime('[%Y-%m-%d %H:%M:%S] ')
            message = timestamp + message
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _normalize_basin_id(basin_id):
    if isinstance(basin_id, bytes):
        return basin_id.decode("utf-8")
    return str(basin_id)


def _load_all_basin_ids_from_npz(basin_data_file):
    with np.load(basin_data_file, allow_pickle=True) as basin_data:
        if "segment_ids" not in basin_data:
            raise ValueError(f"'segment_ids' not found in basin data file: {basin_data_file}")
        return [_normalize_basin_id(basin_id) for basin_id in basin_data["segment_ids"]]


def _load_all_basin_ids_from_csv_dir(basin_data_dir):
    basin_data_dir = Path(basin_data_dir)
    if not basin_data_dir.is_dir():
        raise ValueError(f"basin_data_dir must be a directory: {basin_data_dir}")
    basin_ids = []
    for csv_path in sorted(basin_data_dir.glob("*.csv")):
        stem = csv_path.stem
        if stem in {"basin_registry", "schema"}:
            continue
        basin_id = stem[5:] if stem.startswith("basin") else stem
        if basin_id:
            basin_ids.append(basin_id)
    if not basin_ids:
        raise ValueError(f"No basin CSV files found in: {basin_data_dir}")
    return basin_ids


def _load_all_basin_ids(args):
    fmt = str(getattr(args, "basin_data_format", "npz")).lower()
    if fmt == "npz":
        return _load_all_basin_ids_from_npz(args.basin_data_file)
    if fmt == "csv":
        return _load_all_basin_ids_from_csv_dir(args.basin_data_dir)
    raise ValueError(f"Unsupported basin_data_format: {fmt}")


def _load_basin_set_ids(basin_set_dir, basin_set_name):
    if not basin_set_name:
        return None
    set_path = Path(basin_set_dir) / f"{basin_set_name}.txt"
    if not set_path.is_file():
        raise ValueError(f"Basin set file not found: {set_path}")
    ids = []
    for line in set_path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        ids.append(_normalize_basin_id(s))
    if not ids:
        raise ValueError(f"Basin set {basin_set_name} is empty: {set_path}")
    return ids


# Hardcoded tiny-catchment IDs (num_relevant_grids < 5), keyed by dataset collection.
TINY_CATCHMENT_IDS_LT5_BY_COLLECTION = {
    "37basins": [
        "51_2",
        "208_1",
        "360_1",
        "580_1",
        "1260_1",
        "144_1",
        "200_1",
        "211_1",
        "369_1",
        "612_1",
    ],
    "16basins": [
        "612_1",
        "144_1",
        "208_1",
    ],
}


def _default_data_paths(basin_collection):
    base_dir = os.path.join("data", basin_collection)
    return {
        "base_dir": base_dir,
        "basin_data_file": os.path.join(base_dir, "drb_salinity_selected_basins.npz"),
        "basin_data_file_upstream": os.path.join(base_dir, "drb_salinity_selected_basins_with_upstream_sim.npz"),
        "basin_data_dir": os.path.join(base_dir, "basin_timeseries_csv"),
        "basin_set_dir": os.path.join(base_dir, "basin_sets"),
        "conus404_dir": os.path.join(base_dir, "individual_basins_conus"),
        "dem_4km_dir": os.path.join(base_dir, "individual_basins_dem_4km_with_flowpath"),
        "nlcd_dir": os.path.join(base_dir, "individual_basin_nlcd_4km"),
    }


def _configure_data_paths(args):
    if not hasattr(args, "basin_data_format") or args.basin_data_format is None:
        args.basin_data_format = "npz"
    path_cfg = _default_data_paths(args.basin_collection)
    if not hasattr(args, "basin_data_dir") or args.basin_data_dir is None:
        args.basin_data_dir = path_cfg["basin_data_dir"]
    if not hasattr(args, "basin_set_dir") or args.basin_set_dir is None:
        args.basin_set_dir = path_cfg["basin_set_dir"]

    fmt = str(args.basin_data_format).lower()
    if fmt == "npz":
        if args.basin_data_file is None:
            args.basin_data_file = path_cfg["basin_data_file"]
        if args.use_upstream_sim:
            args.basin_data_file = path_cfg["basin_data_file_upstream"]
    elif fmt == "csv":
        if args.use_upstream_sim:
            print("[WARN] use_upstream_sim is ignored when basin_data_format=csv.")
    else:
        raise ValueError(f"Unsupported basin_data_format: {args.basin_data_format}")

    basin_set_ids = _load_basin_set_ids(args.basin_set_dir, getattr(args, "basin_set_name", None))
    if basin_set_ids is not None:
        if args.basin_ids is not None:
            raise ValueError("Use either --basin_ids or --basin_set_name, not both.")
        args.basin_ids = basin_set_ids
        print(
            f"[INFO] Loaded basin set '{args.basin_set_name}' with {len(args.basin_ids)} basins "
            f"from {Path(args.basin_set_dir) / (args.basin_set_name + '.txt')}"
        )

    if args.conus404_dir is None:
        args.conus404_dir = path_cfg["conus404_dir"]
    return path_cfg


def _json_safe_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return value


def save_run_metadata(args, save_dir, run_type):
    metadata = {k: _json_safe_value(v) for k, v in vars(args).items()}
    metadata["run_type"] = run_type
    metadata["save_dir"] = str(Path(save_dir).resolve())
    path = Path(save_dir) / "run_metadata.json"
    with path.open("w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(f"[INFO] Run metadata saved to: {path}")
    return path


def _run_scaled_gamma_visualization_notebooks(run_dir):
    """
    Auto-execute scaled-gamma visualization notebooks for a finished run.
    """
    jupyter_path = shutil.which("jupyter")
    if jupyter_path is None:
        print("[WARN] Skipping gamma notebook auto-visualization: 'jupyter' not found in PATH.")
        return

    repo_root = Path(__file__).resolve().parent
    notebook_paths = [
        repo_root / "visualization" / "gamma_event_cell_map_visualization.ipynb",
    ]

    env = os.environ.copy()
    env["RUN_DIR_ABS"] = str(Path(run_dir).resolve())
    env["JUPYTER_CONFIG_DIR"] = str(repo_root / ".jupyter")
    env["MPLCONFIGDIR"] = str(repo_root / ".cache" / "matplotlib")
    env["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
    Path(env["JUPYTER_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    for nb_path in notebook_paths:
        if not nb_path.exists():
            print(f"[WARN] Skipping missing notebook: {nb_path}")
            continue

        cmd = [
            jupyter_path,
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(nb_path),
            "--inplace",
        ]
        print(f"[INFO] Auto-running notebook: {nb_path}")
        result = subprocess.run(cmd, cwd=str(repo_root), env=env, check=False)
        if result.returncode != 0:
            print(
                f"[WARN] Notebook execution failed (exit={result.returncode}): {nb_path}. "
                "You can still run it manually."
            )
        else:
            print(f"[INFO] Notebook execution completed: {nb_path}")


def _apply_tiny_catchment_filter(args):
    if not args.exclude_tiny_catchments:
        return args.basin_ids

    if args.basin_ids is None:
        selected_ids = _load_all_basin_ids(args)
        print(f"[INFO] Starting from all basins: {len(selected_ids)}")
    else:
        selected_ids = [_normalize_basin_id(basin_id) for basin_id in args.basin_ids]
        print(f"[INFO] Starting from basin_ids: {len(selected_ids)}")

    tiny_ids = list(TINY_CATCHMENT_IDS_LT5_BY_COLLECTION.get(args.basin_collection, []))
    tiny_set = set(tiny_ids)
    filtered_ids = [basin_id for basin_id in selected_ids if basin_id not in tiny_set]
    removed_ids = [basin_id for basin_id in selected_ids if basin_id in tiny_set]

    print(
        f"[INFO] Tiny catchment filter enabled (<5 valid cells, collection={args.basin_collection}):"
    )
    if tiny_ids:
        print(f"[INFO]   {', '.join(tiny_ids)}")
    else:
        print("[INFO]   (no tiny IDs configured for this collection)")
    print(f"[INFO] Removed from this run: {len(removed_ids)}")
    if removed_ids:
        print(f"[INFO]   {', '.join(removed_ids)}")

    if len(filtered_ids) == 0:
        raise ValueError("No basins left after excluding tiny catchments.")
    print(f"[INFO] Basins used for dataloaders: {len(filtered_ids)}")
    return filtered_ids


def RMSE(yhat, y):
    mask = ~torch.isnan(y)
    if torch.sum(mask) == 0:
        return torch.tensor(float('nan'))
    y_masked = y[mask]
    yhat_masked = yhat[mask]
    mse = torch.mean(torch.square(yhat_masked - y_masked))
    return torch.sqrt(mse)


def KGE(yhat, y):
    mask = ~torch.isnan(y)
    if torch.sum(mask) == 0:
        return torch.tensor(float('nan'))
    y_masked = y[mask]
    yhat_masked = yhat[mask]
    y_mean = torch.mean(y_masked)
    yhat_mean = torch.mean(yhat_masked)
    numerator = torch.sum((y_masked - y_mean) * (yhat_masked - yhat_mean))
    denominator = torch.sqrt(torch.sum((y_masked - y_mean)**2) * torch.sum((yhat_masked - yhat_mean)**2))
    r = numerator / (denominator + 1e-10)
    beta = torch.std(yhat_masked) / (torch.std(y_masked) + 1e-10)
    gamma = yhat_mean / (y_mean + 1e-10)
    return 1 - torch.sqrt((r - 1)**2 + (beta - 1)**2 + (gamma - 1)**2)


def _unpack_batch(batch):
    if len(batch) == 6:
        basin_features, spatial_features, conus_mask, labels, simulations, basin_idx = batch
        dem_features = None
        dem_to_conus = None
    elif len(batch) == 8:
        basin_features, spatial_features, conus_mask, labels, simulations, basin_idx, dem_features, dem_to_conus = batch
    else:
        raise ValueError(f"Unexpected batch length: {len(batch)}")
    return (
        basin_features, spatial_features, conus_mask, labels, simulations, basin_idx,
        dem_features, dem_to_conus
    )


def _predict_sequence(model, basin_features, spatial_features, conus_mask, dem_features=None,
                      dem_to_conus=None, return_pattern_demand=False):
    kwargs = {}
    if dem_features is not None and hasattr(model, "dem_feature_dim") and model.dem_feature_dim > 0:
        kwargs["dem_features"] = dem_features
        kwargs["dem_to_conus"] = dem_to_conus
    if return_pattern_demand:
        kwargs["return_pattern_demand"] = True
    return model.predict_sequence(basin_features, spatial_features, conus_mask, **kwargs)


def _predict_sequence_with_attention(model, basin_features, spatial_features, conus_mask,
                                     dem_features=None, dem_to_conus=None,
                                     return_bias=False, return_nobias=False,
                                     return_patterns=False):
    kwargs = {}
    if dem_features is not None and hasattr(model, "dem_feature_dim") and model.dem_feature_dim > 0:
        kwargs["dem_features"] = dem_features
        kwargs["dem_to_conus"] = dem_to_conus
    return model.predict_sequence_with_attention(
        basin_features, spatial_features, conus_mask,
        return_bias=return_bias, return_nobias=return_nobias,
        return_patterns=return_patterns, **kwargs
    )


def _has_scaled_gamma(model):
    agg = getattr(model, "temporal_aggregator", None)
    return agg is not None and getattr(agg, "lag_window", 0) > 0


def _get_scaled_gamma_prior_scales(model):
    alpha_scale = getattr(model, "scaled_gamma_alpha_prior_scale", None)
    theta_scale = getattr(model, "scaled_gamma_theta_prior_scale", None)
    alpha_val = None if alpha_scale is None else float(alpha_scale.detach().cpu().item())
    theta_val = None if theta_scale is None else float(theta_scale.detach().cpu().item())
    return alpha_val, theta_val


def _masked_cell_mean(x, valid_mask):
    """
    Args:
        x: [B, N] or [B, N, D]
        valid_mask: [B, N] bool
    """
    valid = valid_mask.to(dtype=x.dtype)
    denom = valid.sum(dim=1).clamp_min(1.0)
    if x.ndim == 2:
        return (x * valid).sum(dim=1) / denom
    if x.ndim == 3:
        return (x * valid.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
    raise ValueError(f"Unsupported tensor ndim for masked mean: {x.ndim}")


def _masked_tensor_range(x, valid_mask):
    """
    Args:
        x: [B, N] or [B, N, D]
        valid_mask: [B, N] bool
    Returns:
        (min, max) over valid entries
    """
    if x.ndim == 2:
        vals = x[valid_mask]
    elif x.ndim == 3:
        vals = x[valid_mask.unsqueeze(-1).expand_as(x)]
    else:
        raise ValueError(f"Unsupported tensor ndim for masked range: {x.ndim}")
    if vals.numel() == 0:
        return float("nan"), float("nan")
    return float(vals.min().item()), float(vals.max().item())


def _scaled_gamma_step_outputs(agg, spatial_features, t, alpha_prior=None, theta_prior=None):
    """
    Args:
        agg: ScaledGammaTemporalAggregator
        spatial_features: [B, T, C, H, W]
        t: target day index in [0, T-1]
    Returns:
        alpha: [B, N, C]
        theta: [B, N, C]
        lag_weights: [B, N, C, L]
    """
    alpha, theta, lag_weights, _, _, _ = agg.step_params(
        spatial_features,
        t,
        alpha_prior=alpha_prior,
        theta_prior=theta_prior,
    )
    return alpha, theta, lag_weights


def _scaled_gamma_step_outputs_for_model(model, spatial_features, t,
                                         alpha_prior=None, theta_prior=None):
    agg = model.temporal_aggregator
    # Under FiLM, gamma only sees the CONUS channels (NLCD is fused separately).
    if getattr(model, "nlcd_separate", False):
        spatial_features = spatial_features[:, :, :model._cnn_in, :, :]
    return _scaled_gamma_step_outputs(
        agg,
        spatial_features,
        t,
        alpha_prior=alpha_prior,
        theta_prior=theta_prior,
    )


def _compute_scaled_gamma_batch_stats(model, spatial_features, conus_mask, return_per_channel=False,
                                      dem_features=None, dem_to_conus=None, return_priors=False,
                                      return_per_cell=False, basin_seq_len=None):
    """
    Compute sample-level gamma parameter summaries over one batch.
    Args:
        spatial_features: [B, T_spatial, C, H, W]
        conus_mask: [B, N]
        basin_seq_len: number of basin-aligned timesteps to report. If None,
            uses the full spatial seq_len. When the dataset prepends warmup days
            (gamma_lag_window > 0), pass the basin label sequence length so the
            returned arrays cover only basin-aligned days.
    Returns:
        alpha_bt: [B, basin_seq_len]
        theta_bt: [B, basin_seq_len]
        weights_btl: [B, basin_seq_len, L]
        (optional) alpha_btc: [B, basin_seq_len, C]
        (optional) theta_btc: [B, basin_seq_len, C]
        (optional) weights_btcl: [B, basin_seq_len, C, L]
    """
    if not _has_scaled_gamma(model):
        raise ValueError("Scaled-gamma is not enabled for this model.")
    agg = model.temporal_aggregator
    # Under FiLM, gamma only sees CONUS channels (NLCD is fused separately), so the
    # per-channel gamma export must drop the NLCD channels to stay consistent.
    if getattr(model, "nlcd_separate", False):
        spatial_features = spatial_features[:, :, :model._cnn_in, :, :]
    batch_size, spatial_seq_len, _, h, w = spatial_features.shape
    if basin_seq_len is None:
        basin_seq_len = spatial_seq_len
    spatial_offset = spatial_seq_len - basin_seq_len
    if spatial_offset < 0:
        raise ValueError(
            f"basin_seq_len {basin_seq_len} > spatial seq_len {spatial_seq_len}; "
            "warmup offset cannot be negative."
        )
    seq_len = basin_seq_len
    num_cells = h * w
    history_length = agg.history_length
    num_channels = spatial_features.shape[2]

    if conus_mask is None:
        valid_mask = torch.ones((batch_size, num_cells), device=spatial_features.device, dtype=torch.bool)
    else:
        valid_mask = conus_mask > 0
        if valid_mask.shape[1] != num_cells:
            raise ValueError(
                f"CONUS mask size {valid_mask.shape[1]} does not match spatial cells {num_cells}."
            )

    alpha_bt = torch.zeros((batch_size, seq_len), device=spatial_features.device, dtype=spatial_features.dtype)
    theta_bt = torch.zeros((batch_size, seq_len), device=spatial_features.device, dtype=spatial_features.dtype)
    weights_btl = torch.zeros(
        (batch_size, seq_len, history_length),
        device=spatial_features.device,
        dtype=spatial_features.dtype
    )
    alpha_btc = None
    theta_btc = None
    weights_btcl = None
    alpha_btnc = None
    theta_btnc = None
    weights_btncl = None
    if return_per_channel:
        alpha_btc = torch.zeros(
            (batch_size, seq_len, num_channels),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
        theta_btc = torch.zeros(
            (batch_size, seq_len, num_channels),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
        weights_btcl = torch.zeros(
            (batch_size, seq_len, num_channels, history_length),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
    if return_per_cell:
        alpha_btnc = torch.zeros(
            (batch_size, seq_len, num_cells, num_channels),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
        theta_btnc = torch.zeros(
            (batch_size, seq_len, num_cells, num_channels),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
        weights_btncl = torch.zeros(
            (batch_size, seq_len, num_cells, num_channels, history_length),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )

    alpha_prior_bt = None
    theta_prior_bt = None
    alpha_prior_btc = None
    theta_prior_btc = None
    if return_priors:
        alpha_prior_bt = torch.full(
            (batch_size, seq_len),
            float("nan"),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
        theta_prior_bt = torch.full(
            (batch_size, seq_len),
            float("nan"),
            device=spatial_features.device,
            dtype=spatial_features.dtype
        )
        if return_per_channel:
            alpha_prior_btc = torch.full(
                (batch_size, seq_len, num_channels),
                float("nan"),
                device=spatial_features.device,
                dtype=spatial_features.dtype
            )
            theta_prior_btc = torch.full(
                (batch_size, seq_len, num_channels),
                float("nan"),
                device=spatial_features.device,
                dtype=spatial_features.dtype
            )

    alpha_prior = None
    theta_prior = None
    flow_z = None
    if hasattr(model, "build_scaled_gamma_priors"):
        alpha_prior, theta_prior = model.build_scaled_gamma_priors(
            grid_features_seq=spatial_features,
            grid_mask=conus_mask,
            dem_features=dem_features,
            dem_to_conus=dem_to_conus,
        )
    if return_per_cell and hasattr(model, "_build_flowpath_theta_prior"):
        flow_z = model._build_flowpath_theta_prior(
            grid_features_seq=spatial_features,
            grid_mask=conus_mask,
            dem_features=dem_features,
            dem_to_conus=dem_to_conus,
        )
    if return_priors:
        if alpha_prior is not None:
            alpha_prior_cell = alpha_prior if alpha_prior.ndim == 2 else alpha_prior.mean(dim=-1)
            alpha_prior_b = _masked_cell_mean(alpha_prior_cell, valid_mask)
            alpha_prior_bt[:, :] = alpha_prior_b.unsqueeze(-1)
            if return_per_channel:
                if alpha_prior.ndim == 3:
                    alpha_prior_bc = _masked_cell_mean(alpha_prior, valid_mask)
                else:
                    alpha_prior_bc = alpha_prior_b.unsqueeze(-1).expand(-1, num_channels)
                alpha_prior_btc[:, :, :] = alpha_prior_bc.unsqueeze(1)
        if theta_prior is not None:
            theta_prior_cell = theta_prior if theta_prior.ndim == 2 else theta_prior.mean(dim=-1)
            theta_prior_b = _masked_cell_mean(theta_prior_cell, valid_mask)
            theta_prior_bt[:, :] = theta_prior_b.unsqueeze(-1)
            if return_per_channel:
                if theta_prior.ndim == 3:
                    theta_prior_bc = _masked_cell_mean(theta_prior, valid_mask)
                else:
                    theta_prior_bc = theta_prior_b.unsqueeze(-1).expand(-1, num_channels)
                theta_prior_btc[:, :, :] = theta_prior_bc.unsqueeze(1)

    for t in range(seq_len):
        alpha, theta, lag_weights = _scaled_gamma_step_outputs_for_model(
            model,
            spatial_features,
            t + spatial_offset,
            alpha_prior=alpha_prior,
            theta_prior=theta_prior,
        )
        # Per-channel gamma outputs are averaged over channels for scalar diagnostics/exports.
        alpha_cell = alpha.mean(dim=-1)       # [B, N]
        theta_cell = theta.mean(dim=-1)       # [B, N]
        lag_w_cell = lag_weights.mean(dim=2)  # [B, N, L]
        alpha_bt[:, t] = _masked_cell_mean(alpha_cell, valid_mask)
        theta_bt[:, t] = _masked_cell_mean(theta_cell, valid_mask)
        weights_btl[:, t, :] = _masked_cell_mean(lag_w_cell, valid_mask)
        if return_per_channel:
            alpha_btc[:, t, :] = _masked_cell_mean(alpha, valid_mask)  # [B, C]
            theta_btc[:, t, :] = _masked_cell_mean(theta, valid_mask)  # [B, C]
            valid = valid_mask.to(dtype=lag_weights.dtype)
            denom = valid.sum(dim=1).clamp_min(1.0).view(batch_size, 1, 1)
            weights_btcl[:, t, :, :] = (
                lag_weights * valid.unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=1) / denom
        if return_per_cell:
            alpha_btnc[:, t, :, :] = alpha
            theta_btnc[:, t, :, :] = theta
            weights_btncl[:, t, :, :, :] = lag_weights

    alpha_prior_bnc = None
    theta_prior_bnc = None
    if return_per_cell:
        if alpha_prior is None:
            alpha_prior_bnc = torch.zeros(
                (batch_size, num_cells, num_channels),
                device=spatial_features.device,
                dtype=spatial_features.dtype
            )
        elif alpha_prior.ndim == 2:
            alpha_prior_bnc = alpha_prior.unsqueeze(-1).expand(-1, -1, num_channels)
        else:
            alpha_prior_bnc = alpha_prior

        if theta_prior is None:
            theta_prior_bnc = torch.zeros(
                (batch_size, num_cells, num_channels),
                device=spatial_features.device,
                dtype=spatial_features.dtype
            )
        elif theta_prior.ndim == 2:
            theta_prior_bnc = theta_prior.unsqueeze(-1).expand(-1, -1, num_channels)
        else:
            theta_prior_bnc = theta_prior

        if flow_z is not None and flow_z.ndim != 2:
            raise ValueError(f"Expected flow_z shape [B, N], got {tuple(flow_z.shape)}")

    if return_per_channel and return_priors and return_per_cell:
        return (
            alpha_bt, theta_bt, weights_btl,
            alpha_btc, theta_btc, weights_btcl,
            alpha_prior_bt, theta_prior_bt,
            alpha_prior_btc, theta_prior_btc,
            alpha_btnc, theta_btnc, weights_btncl,
            alpha_prior_bnc, theta_prior_bnc,
            flow_z, valid_mask,
        )
    if return_per_channel and return_priors:
        return (
            alpha_bt, theta_bt, weights_btl,
            alpha_btc, theta_btc, weights_btcl,
            alpha_prior_bt, theta_prior_bt,
            alpha_prior_btc, theta_prior_btc,
        )
    if return_per_channel:
        return alpha_bt, theta_bt, weights_btl, alpha_btc, theta_btc, weights_btcl
    if return_priors:
        return alpha_bt, theta_bt, weights_btl, alpha_prior_bt, theta_prior_bt
    return alpha_bt, theta_bt, weights_btl


def _infer_spatial_channel_names(dataset, num_channels):
    """
    Infer channel names for CONUS spatial inputs.
    This is best-effort and keeps generic fallbacks when metadata is unavailable.
    """
    names = list(getattr(dataset, "conus404_vars", ["T2", "PREC_ACC_NC", "SNOW_ACC_NC"]))
    if getattr(dataset, "include_latlon", False):
        names.extend(["lat", "lon"])

    if getattr(dataset, "use_nlcd", False):
        nlcd_ch = 0
        nlcd_arr = getattr(dataset, "nlcd", None)
        if nlcd_arr is not None and hasattr(nlcd_arr, "shape") and len(nlcd_arr.shape) >= 3:
            nlcd_ch = int(nlcd_arr.shape[2])
        else:
            nlcd_ch = max(0, num_channels - len(names))
        names.extend([f"nlcd_{i}" for i in range(nlcd_ch)])

    if len(names) < num_channels:
        names.extend([f"channel_{i}" for i in range(len(names), num_channels)])
    if len(names) > num_channels:
        names = names[:num_channels]
    return names


def plot_training_curves(
    train_loss,
    val_loss,
    train_RMSE,
    val_RMSE,
    train_KGE,
    val_KGE,
    save_path,
    title_prefix="",
    loss_label="MSE Loss",
):
    title_prefix = f"{title_prefix.strip()} " if title_prefix else ""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(train_loss, label='Train')
    axes[0].plot(val_loss, label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel(loss_label)
    axes[0].set_title(f'{title_prefix}Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(train_RMSE, label='Train')
    axes[1].plot(val_RMSE, label='Val')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('RMSE')
    axes[1].set_title(f'{title_prefix}RMSE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(train_KGE, label='Train')
    axes[2].plot(val_KGE, label='Val')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KGE')
    axes[2].set_title(f'{title_prefix}KGE')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _build_optimizer(
    model,
    learning_rate,
    weight_decay,
):
    # The attention-bias residuals start at/near zero; applying weight decay to
    # their gains either suppresses learning or increases the near-zero pattern
    # gain by pulling a negative raw parameter toward 0.
    no_decay_params = []
    decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "hydro_connectivity_bias" in name or "pattern_attention_bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    if not no_decay_params:
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    return torch.optim.Adam(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


def _build_lr_scheduler(
    optimizer,
    lr_schedule,
    max_epochs,
    learning_rate,
    lr_step_epoch,
    lr_step_gamma,
    lr_min_factor,
):
    lr_schedule = str(lr_schedule or "none").lower()
    if lr_schedule == "none":
        return None
    if lr_schedule == "step":
        if lr_step_epoch <= 0:
            raise ValueError("lr_step_epoch must be > 0 when lr_schedule='step'.")
        if not (0 < lr_step_gamma <= 1):
            raise ValueError("lr_step_gamma must be in (0, 1] when lr_schedule='step'.")
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=lr_step_epoch,
            gamma=lr_step_gamma,
        )
    if lr_schedule == "cosine":
        if not (0 <= lr_min_factor <= 1):
            raise ValueError("lr_min_factor must be in [0, 1] when lr_schedule='cosine'.")
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_epochs),
            eta_min=learning_rate * lr_min_factor,
        )
    raise ValueError("lr_schedule must be one of: none, step, cosine.")


def _current_optimizer_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


def _build_basin_proxy_series(
    spatial_features,
    conus_mask,
    proxy_channel_indices,
    proxy_channel_means,
    proxy_channel_stds,
):
    """Reconstruct and spatially average the raw hydrological proxy."""
    if not proxy_channel_indices:
        raise ValueError("proxy_channel_indices must be non-empty.")
    if len(proxy_channel_means) != len(proxy_channel_indices):
        raise ValueError("proxy_channel_means must match proxy_channel_indices.")
    if len(proxy_channel_stds) != len(proxy_channel_indices):
        raise ValueError("proxy_channel_stds must match proxy_channel_indices.")

    idx = torch.as_tensor(proxy_channel_indices, device=spatial_features.device, dtype=torch.long)
    means = torch.as_tensor(
        proxy_channel_means, device=spatial_features.device, dtype=spatial_features.dtype
    ).view(1, 1, -1, 1, 1)
    stds = torch.as_tensor(
        proxy_channel_stds, device=spatial_features.device, dtype=spatial_features.dtype
    ).view(1, 1, -1, 1, 1)
    normalized_proxy = spatial_features.index_select(2, idx)
    proxy_grid = (normalized_proxy * stds + means).sum(dim=2)
    proxy_grid = proxy_grid.reshape(spatial_features.size(0), spatial_features.size(1), -1)

    if conus_mask is None:
        valid = torch.ones(
            (spatial_features.size(0), proxy_grid.size(-1)),
            device=spatial_features.device,
            dtype=spatial_features.dtype,
        )
    else:
        valid = (conus_mask > 0).to(dtype=spatial_features.dtype)
    denominator = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (proxy_grid * valid.unsqueeze(1)).sum(dim=-1) / denominator


def _rolling_log_cq_slope(
    labels,
    proxy_series,
    window,
    min_observations,
    min_log_proxy_std,
):
    """Calculate trailing-window log(C)-log(Q) regression slopes."""
    _, seq_len = labels.shape
    slopes = torch.full_like(labels, float("nan"))
    valid_pair = (
        torch.isfinite(labels)
        & torch.isfinite(proxy_series)
        & (labels > 0)
        & (proxy_series > 0)
    )
    safe_concentration = torch.where(valid_pair, labels, torch.ones_like(labels))
    safe_proxy = torch.where(valid_pair, proxy_series, torch.ones_like(proxy_series))
    log_concentration = torch.log(safe_concentration)
    log_proxy = torch.log(safe_proxy)

    for t in range(seq_len):
        start = max(0, t - window + 1)
        valid = valid_pair[:, start:t + 1]
        count = valid.sum(dim=1)
        denominator = count.clamp_min(1).to(dtype=labels.dtype)
        valid_float = valid.to(dtype=labels.dtype)
        concentration_window = log_concentration[:, start:t + 1]
        proxy_window = log_proxy[:, start:t + 1]
        concentration_mean = (concentration_window * valid_float).sum(dim=1) / denominator
        proxy_mean = (proxy_window * valid_float).sum(dim=1) / denominator
        concentration_centered = concentration_window - concentration_mean.unsqueeze(1)
        proxy_centered = proxy_window - proxy_mean.unsqueeze(1)
        proxy_variance = (
            proxy_centered.square() * valid_float
        ).sum(dim=1) / denominator
        covariance = (
            proxy_centered * concentration_centered * valid_float
        ).sum(dim=1) / denominator
        proxy_std = torch.sqrt(proxy_variance.clamp_min(0.0))
        window_valid = (
            valid_pair[:, t]
            & (count >= min_observations)
            & (proxy_std >= min_log_proxy_std)
            & (proxy_variance > 0)
        )
        slopes[:, t] = torch.where(
            window_valid,
            covariance / proxy_variance.clamp_min(torch.finfo(labels.dtype).eps),
            slopes[:, t],
        )
    return slopes


def _build_cq_slope_pattern_demand_targets(
    labels,
    spatial_features,
    conus_mask,
    proxy_channel_indices,
    proxy_channel_means,
    proxy_channel_stds,
    slope_threshold=0.1,
    slope_window=30,
    min_observations=5,
    min_log_proxy_std=0.1,
):
    """Build dilution/enrichment/chemostasis labels from rolling C-Q slopes.

    Label convention:
      0 = dilution: b < -threshold
      1 = enrichment: b > threshold
      2 = chemostasis: |b| <= threshold
    """
    labels = labels.squeeze(-1) if labels.dim() == 3 else labels
    if labels.dim() != 2:
        raise ValueError(f"Expected labels shape [B,T] or [B,T,1], got {tuple(labels.shape)}.")
    if spatial_features.dim() != 5:
        raise ValueError(
            f"Expected spatial_features shape [B,T,C,H,W], got {tuple(spatial_features.shape)}."
        )
    if slope_threshold < 0:
        raise ValueError("slope_threshold must be >= 0.")
    if slope_window < 2:
        raise ValueError("slope_window must be >= 2.")
    if min_observations < 2 or min_observations > slope_window:
        raise ValueError("min_observations must be between 2 and slope_window.")
    if min_log_proxy_std <= 0:
        raise ValueError("min_log_proxy_std must be > 0.")

    _, seq_len = labels.shape
    spatial_seq_len = spatial_features.size(1)
    spatial_offset = spatial_seq_len - seq_len
    if spatial_offset < 0:
        raise ValueError(
            f"spatial seq_len {spatial_seq_len} is shorter than label seq_len {seq_len}."
        )

    proxy_series = _build_basin_proxy_series(
        spatial_features=spatial_features,
        conus_mask=conus_mask,
        proxy_channel_indices=proxy_channel_indices,
        proxy_channel_means=proxy_channel_means,
        proxy_channel_stds=proxy_channel_stds,
    )
    proxy_series = proxy_series[:, spatial_offset:spatial_offset + seq_len]
    slopes = _rolling_log_cq_slope(
        labels=labels,
        proxy_series=proxy_series,
        window=int(slope_window),
        min_observations=int(min_observations),
        min_log_proxy_std=float(min_log_proxy_std),
    )
    mask = torch.isfinite(slopes)
    target = torch.full_like(labels, PATTERN_NAMES.index("chemostasis"), dtype=torch.long)
    target = torch.where(
        slopes > float(slope_threshold),
        torch.ones_like(target),
        target,
    )
    target = torch.where(
        slopes < -float(slope_threshold),
        torch.zeros_like(target),
        target,
    )
    return target, mask, slopes


def _pattern_demand_supervision_loss(
    pattern_demand,
    labels,
    spatial_features,
    conus_mask,
    proxy_channel_indices,
    proxy_channel_means,
    proxy_channel_stds,
    slope_threshold=0.1,
    slope_window=30,
    min_observations=5,
    min_log_proxy_std=0.1,
):
    target, mask, _ = _build_cq_slope_pattern_demand_targets(
        labels=labels,
        spatial_features=spatial_features,
        conus_mask=conus_mask,
        proxy_channel_indices=proxy_channel_indices,
        proxy_channel_means=proxy_channel_means,
        proxy_channel_stds=proxy_channel_stds,
        slope_threshold=slope_threshold,
        slope_window=slope_window,
        min_observations=min_observations,
        min_log_proxy_std=min_log_proxy_std,
    )
    if not mask.any():
        return None, 0, {name: float("nan") for name in PATTERN_NAMES}
    if pattern_demand.size(-1) < len(PATTERN_NAMES):
        raise ValueError(
            f"pattern_demand has {pattern_demand.size(-1)} channels, "
            f"but supervision expects {len(PATTERN_NAMES)}."
        )
    probs = pattern_demand.clamp_min(1e-8)
    selected = probs[mask].gather(1, target[mask].unsqueeze(1)).squeeze(1)
    nll = -torch.log(selected)
    target_values = target[mask]
    class_rates = {}
    for pattern_idx, pattern_name in enumerate(PATTERN_NAMES):
        class_rate = (target_values == pattern_idx).to(dtype=probs.dtype).mean()
        class_rates[pattern_name] = float(class_rate.detach().item())
    return nll.mean(), int(mask.sum().item()), class_rates


def train_model(model, dl_train, dl_valid, max_epochs, learning_rate, weight_decay,
                grad_clip_max_norm=1.0, save_dir=None, log_attn_logits=False,
                log_attn_softmax=False, lr_schedule="none", lr_step_epoch=25,
                lr_step_gamma=0.2, lr_min_factor=0.1,
                pattern_demand_supervision_weight=0.0,
                pattern_demand_supervision_proxy_channel_indices=None,
                pattern_demand_supervision_proxy_channel_means=None,
                pattern_demand_supervision_proxy_channel_stds=None,
                pattern_demand_supervision_slope_threshold=0.1,
                pattern_demand_supervision_slope_window=30,
                pattern_demand_supervision_min_observations=5,
                pattern_demand_supervision_min_log_proxy_std=0.1):
    if save_dir is None:
        raise ValueError("save_dir must be provided")

    optimizer = _build_optimizer(
        model,
        learning_rate,
        weight_decay,
    )
    scheduler = _build_lr_scheduler(
        optimizer=optimizer,
        lr_schedule=lr_schedule,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
        lr_step_epoch=lr_step_epoch,
        lr_step_gamma=lr_step_gamma,
        lr_min_factor=lr_min_factor,
    )
    if scheduler is None:
        print(f"[INFO] LR schedule: none (lr={learning_rate:g})")
    else:
        print(
            f"[INFO] LR schedule: {lr_schedule} "
            f"(initial_lr={learning_rate:g}, step_epoch={lr_step_epoch}, "
            f"step_gamma={lr_step_gamma:g}, min_factor={lr_min_factor:g})"
        )
    criterion = nn.MSELoss()
    pattern_sup_weight = float(pattern_demand_supervision_weight or 0.0)
    pattern_sup_channels = list(pattern_demand_supervision_proxy_channel_indices or [])
    pattern_sup_means = list(pattern_demand_supervision_proxy_channel_means or [])
    pattern_sup_stds = list(pattern_demand_supervision_proxy_channel_stds or [])
    pattern_sup_enabled = (
        pattern_sup_weight > 0
        and getattr(model, "attention_bias_type", None) == "pattern"
        and bool(pattern_sup_channels)
    )
    if pattern_sup_enabled:
        print(
            "[INFO] Pattern demand supervision: "
            f"weight={pattern_sup_weight:g}, proxy_channels={pattern_sup_channels}, "
            f"slope_threshold={pattern_demand_supervision_slope_threshold:g}, "
            f"slope_window={pattern_demand_supervision_slope_window}, "
            f"min_observations={pattern_demand_supervision_min_observations}, "
            f"min_log_proxy_std={pattern_demand_supervision_min_log_proxy_std:g}"
        )
    elif pattern_sup_weight > 0:
        print(
            "[WARN] Pattern demand supervision requested but disabled "
            "(requires attention_bias_type='pattern' and at least one proxy channel)."
        )

    train_loss_list = []
    val_loss_list = []
    train_RMSE_list = []
    val_RMSE_list = []
    train_KGE_list = []
    val_KGE_list = []

    best_val_score = float('inf')
    _uses_spatial = getattr(model, "uses_spatial", True)

    for epoch in range(max_epochs):
        model.train()
        epoch_train_loss = 0
        epoch_train_sal_loss = 0
        epoch_train_pattern_loss = 0
        epoch_train_pattern_days = 0
        epoch_train_pattern_class_sums = {name: 0.0 for name in PATTERN_NAMES}
        train_batches_used = 0
        all_train_predictions = []
        all_train_labels = []

        for batch_idx, batch in enumerate(dl_train):
            (
                basin_features, spatial_features, conus_mask, labels, _, basin_idx,
                dem_features, dem_to_conus
            ) = _unpack_batch(batch)
            basin_features = basin_features.to(device)
            if _uses_spatial:
                spatial_features = spatial_features.to(device)
                conus_mask = conus_mask.to(device)
            labels = labels.to(device)
            if dem_features is not None:
                dem_features = dem_features.to(device)
            if dem_to_conus is not None:
                dem_to_conus = dem_to_conus.to(device)

            optimizer.zero_grad()
            if (
                batch_idx == 0
                and log_attn_softmax
                and not pattern_sup_enabled
                and hasattr(model, "predict_sequence_with_attention")
            ):
                salinity_predictions, _ = _predict_sequence_with_attention(
                    model, basin_features, spatial_features, conus_mask,
                    dem_features=dem_features, dem_to_conus=dem_to_conus,
                )
            else:
                pred_out = _predict_sequence(
                    model,
                    basin_features,
                    spatial_features,
                    conus_mask,
                    dem_features=dem_features,
                    dem_to_conus=dem_to_conus,
                    return_pattern_demand=pattern_sup_enabled,
                )
                if pattern_sup_enabled:
                    salinity_predictions, pattern_demand = pred_out
                else:
                    salinity_predictions = pred_out

            if batch_idx == 0:
                if log_attn_logits and hasattr(model, "last_qk_stats"):
                    qk_stats = model.last_qk_stats
                    if qk_stats:
                        print(
                            f"[DEBUG] QK logits (train, epoch {epoch+1}): "
                            f"mean={qk_stats['mean']:.4f}, std={qk_stats['std']:.4f}, "
                            f"min={qk_stats['min']:.4f}, max={qk_stats['max']:.4f}"
                        )
                if hasattr(model, "last_hydro_bias_stats"):
                    stats = model.last_hydro_bias_stats
                    if stats:
                        bias_name = getattr(model, "attention_bias_type", "hydro_connectivity")
                        print(
                            f"[DEBUG] Attention bias stats ({bias_name}, train, epoch {epoch+1}): "
                            f"mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
                            f"min={stats['min']:.4f}, max={stats['max']:.4f}"
                        )
                if hasattr(model, "last_pattern_stats"):
                    pattern_stats = model.last_pattern_stats
                    if pattern_stats:
                        demand_parts = []
                        supply_parts = []
                        for pattern_name in PATTERN_NAMES:
                            demand_key = f"demand_{pattern_name}"
                            supply_key = f"supply_{pattern_name}"
                            if demand_key in pattern_stats and supply_key in pattern_stats:
                                demand_parts.append(f"{pattern_name} {pattern_stats[demand_key]:.4f}")
                                supply_parts.append(f"{pattern_name} {pattern_stats[supply_key]:.4f}")
                        print(
                            f"[DEBUG] Pattern demand/supply (train, epoch {epoch+1}): "
                            f"demand=[{', '.join(demand_parts)}], "
                            f"supply=[{', '.join(supply_parts)}]"
                        )
                if log_attn_softmax and hasattr(model, "last_attn_stats"):
                    attn_stats = model.last_attn_stats
                    if attn_stats:
                        print(
                            f"[DEBUG] Attn softmax (train, epoch {epoch+1}): "
                            f"max={attn_stats['max']:.4f}, mean_max={attn_stats['mean_max']:.4f}"
                        )
                if _has_scaled_gamma(model):
                    with torch.no_grad():
                        t_probe = min(model.temporal_aggregator.lag_window, spatial_features.size(1) - 1)
                        alpha_prior = None
                        theta_prior = None
                        if hasattr(model, "build_scaled_gamma_priors"):
                            alpha_prior, theta_prior = model.build_scaled_gamma_priors(
                                grid_features_seq=spatial_features,
                                grid_mask=conus_mask,
                                dem_features=dem_features,
                                dem_to_conus=dem_to_conus,
                            )
                        alpha_prior_scale, theta_prior_scale = _get_scaled_gamma_prior_scales(model)
                        if alpha_prior_scale is not None or theta_prior_scale is not None:
                            alpha_scale_str = "None" if alpha_prior_scale is None else f"{alpha_prior_scale:.4f}"
                            theta_scale_str = "None" if theta_prior_scale is None else f"{theta_prior_scale:.4f}"
                            print(
                                f"[DEBUG] Gamma prior scales (train, epoch {epoch+1}): "
                                f"alpha_scale={alpha_scale_str}, theta_scale={theta_scale_str}"
                            )
                        alpha_cell, theta_cell, lag_w_cell = _scaled_gamma_step_outputs_for_model(
                            model,
                            spatial_features,
                            t_probe,
                            alpha_prior=alpha_prior,
                            theta_prior=theta_prior,
                        )
                        valid_mask = conus_mask > 0
                        alpha_mean = _masked_cell_mean(alpha_cell.mean(dim=-1), valid_mask).mean().item()
                        theta_mean = _masked_cell_mean(theta_cell.mean(dim=-1), valid_mask).mean().item()
                        mean_curve = _masked_cell_mean(lag_w_cell.mean(dim=2), valid_mask).mean(dim=0)
                        lag_axis = torch.arange(
                            mean_curve.numel(), device=mean_curve.device, dtype=mean_curve.dtype
                        )
                        expected_lag = float((mean_curve * lag_axis).sum().item())
                        peak_lag = int(torch.argmax(mean_curve).item())
                        print(
                            f"[DEBUG] Gamma params (train, epoch {epoch+1}, t={t_probe}): "
                            f"alpha_mean={alpha_mean:.4f}, theta_mean={theta_mean:.4f}, "
                            f"expected_lag={expected_lag:.4f}, peak_lag={peak_lag}"
                        )
                        if hasattr(model.temporal_aggregator, "step_logit_components"):
                            # Under FiLM, gamma sees CONUS channels only (NLCD fused separately).
                            spatial_for_gamma = (
                                spatial_features[:, :, :model._cnn_in, :, :]
                                if getattr(model, "nlcd_separate", False) else spatial_features
                            )
                            comp = model.temporal_aggregator.step_logit_components(
                                spatial_for_gamma,
                                t_probe,
                                alpha_prior=alpha_prior,
                                theta_prior=theta_prior,
                            )
                            theta_resid_raw_min, theta_resid_raw_max = _masked_tensor_range(
                                comp["theta_logits_raw"], valid_mask
                            )
                            theta_fused_min, theta_fused_max = _masked_tensor_range(
                                comp["theta_logits_fused"], valid_mask
                            )
                            theta_prior_t = comp["theta_prior"]
                            alpha_prior_t = comp["alpha_prior"]
                            if alpha_prior_t is not None:
                                alpha_prior_min, alpha_prior_max = _masked_tensor_range(
                                    alpha_prior_t, valid_mask
                                )
                                print(
                                    f"[DEBUG] Gamma alpha prior range (train, epoch {epoch+1}, t={t_probe}): "
                                    f"min={alpha_prior_min:.4f}, max={alpha_prior_max:.4f}"
                                )
                            if theta_prior_t is not None:
                                theta_prior_min, theta_prior_max = _masked_tensor_range(
                                    theta_prior_t, valid_mask
                                )
                                print(
                                    f"[DEBUG] Gamma theta prior range (train, epoch {epoch+1}, t={t_probe}): "
                                    f"min={theta_prior_min:.4f}, max={theta_prior_max:.4f}"
                                )
                            print(
                                f"[DEBUG] Gamma theta residual range (train, epoch {epoch+1}, t={t_probe}): "
                                f"raw_min={theta_resid_raw_min:.4f}, raw_max={theta_resid_raw_max:.4f}"
                            )
                            print(
                                f"[DEBUG] Gamma theta fused-logit range (train, epoch {epoch+1}, t={t_probe}): "
                                f"min={theta_fused_min:.4f}, max={theta_fused_max:.4f}"
                            )
            predictions = salinity_predictions.squeeze(-1)  # [batch, seq]
            labels_ = labels.squeeze(-1)

            sal_mask = ~torch.isnan(labels_)
            if torch.sum(sal_mask) == 0:
                continue

            sal_loss = criterion(predictions[sal_mask], labels_[sal_mask])
            loss = sal_loss
            pattern_loss = None
            pattern_days = 0
            pattern_class_rates = {name: float("nan") for name in PATTERN_NAMES}
            if pattern_sup_enabled:
                pattern_loss, pattern_days, pattern_class_rates = _pattern_demand_supervision_loss(
                    pattern_demand=pattern_demand,
                    labels=labels_,
                    spatial_features=spatial_features,
                    conus_mask=conus_mask,
                    proxy_channel_indices=pattern_sup_channels,
                    proxy_channel_means=pattern_sup_means,
                    proxy_channel_stds=pattern_sup_stds,
                    slope_threshold=pattern_demand_supervision_slope_threshold,
                    slope_window=pattern_demand_supervision_slope_window,
                    min_observations=pattern_demand_supervision_min_observations,
                    min_log_proxy_std=pattern_demand_supervision_min_log_proxy_std,
                )
                if pattern_loss is not None:
                    loss = loss + pattern_sup_weight * pattern_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_max_norm)
            optimizer.step()

            epoch_train_loss += loss.item()
            epoch_train_sal_loss += sal_loss.item()
            if pattern_loss is not None:
                epoch_train_pattern_loss += pattern_loss.item()
                epoch_train_pattern_days += pattern_days
                for pattern_name, class_rate in pattern_class_rates.items():
                    if np.isfinite(class_rate):
                        epoch_train_pattern_class_sums[pattern_name] += class_rate * pattern_days
            train_batches_used += 1
            all_train_predictions.append(predictions.detach())
            all_train_labels.append(labels_.detach())

        if train_batches_used > 0:
            avg_train_loss = epoch_train_loss / train_batches_used
            avg_train_sal_loss = epoch_train_sal_loss / train_batches_used
        else:
            avg_train_loss = float("nan")
            avg_train_sal_loss = float("nan")
        train_loss_list.append(avg_train_loss)
        if epoch_train_pattern_days > 0:
            avg_train_pattern_loss = epoch_train_pattern_loss / train_batches_used
            train_pattern_class_rates = {
                pattern_name: epoch_train_pattern_class_sums[pattern_name] / epoch_train_pattern_days
                for pattern_name in PATTERN_NAMES
            }
        else:
            avg_train_pattern_loss = float("nan")
            train_pattern_class_rates = {name: float("nan") for name in PATTERN_NAMES}

        if len(all_train_predictions) > 0:
            all_train_predictions = torch.cat(all_train_predictions, dim=0)
            all_train_labels = torch.cat(all_train_labels, dim=0)
            train_RMSE = RMSE(all_train_predictions, all_train_labels)
            train_KGE = KGE(all_train_predictions, all_train_labels)
        else:
            train_RMSE = torch.tensor(float("nan"))
            train_KGE = torch.tensor(float("nan"))
        train_RMSE_list.append(train_RMSE.item())
        train_KGE_list.append(train_KGE.item())

        model.eval()
        epoch_val_loss = 0
        val_batches_used = 0
        all_val_predictions = []
        all_val_labels = []

        with torch.no_grad():
            for batch in dl_valid:
                (
                    basin_features, spatial_features, conus_mask, labels, _, basin_idx,
                    dem_features, dem_to_conus
                ) = _unpack_batch(batch)
                basin_features = basin_features.to(device)
                if _uses_spatial:
                    spatial_features = spatial_features.to(device)
                    conus_mask = conus_mask.to(device)
                labels = labels.to(device)
                if dem_features is not None:
                    dem_features = dem_features.to(device)
                if dem_to_conus is not None:
                    dem_to_conus = dem_to_conus.to(device)

                salinity_predictions = _predict_sequence(
                    model,
                    basin_features,
                    spatial_features,
                    conus_mask,
                    dem_features=dem_features,
                    dem_to_conus=dem_to_conus,
                )
                predictions = salinity_predictions.squeeze(-1)
                labels_ = labels.squeeze(-1)

                sal_mask = ~torch.isnan(labels_)
                if torch.sum(sal_mask) == 0:
                    continue

                loss = criterion(predictions[sal_mask], labels_[sal_mask])
                epoch_val_loss += loss.item()
                val_batches_used += 1

                all_val_predictions.append(predictions.detach())
                all_val_labels.append(labels_.detach())

        if val_batches_used > 0:
            avg_val_loss = epoch_val_loss / val_batches_used
        else:
            avg_val_loss = float("nan")
        val_loss_list.append(avg_val_loss)

        if len(all_val_predictions) > 0:
            all_val_predictions = torch.cat(all_val_predictions, dim=0)
            all_val_labels = torch.cat(all_val_labels, dim=0)
            val_RMSE = RMSE(all_val_predictions, all_val_labels)
            val_KGE = KGE(all_val_predictions, all_val_labels)
        else:
            val_RMSE = torch.tensor(float("nan"))
            val_KGE = torch.tensor(float("nan"))
        val_RMSE_list.append(val_RMSE.item())
        val_KGE_list.append(val_KGE.item())

        msg = (
            f"Epoch {epoch+1:3d}/{max_epochs} | "
            f"LR: {_current_optimizer_lr(optimizer):.6g} | "
            f"Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | "
            f"Train RMSE: {train_RMSE:.4f} | Val RMSE: {val_RMSE:.4f} | "
            f"Train KGE: {train_KGE:.4f} | Val KGE: {val_KGE:.4f}"
        )
        if pattern_sup_enabled:
            class_rate_msg = ", ".join(
                f"{pattern_name}={train_pattern_class_rates[pattern_name]:.3f}"
                for pattern_name in PATTERN_NAMES
            )
            msg += (
                f" | Sal MSE: {avg_train_sal_loss:.6f} | "
                f"Demand CE: {avg_train_pattern_loss:.6f} | "
                f"Demand days: {epoch_train_pattern_days} | "
                f"Demand labels: {class_rate_msg}"
            )
        print(msg)

        score = float(val_RMSE.item())
        score_name = "Val RMSE"
        if np.isfinite(score) and score < best_val_score:
            best_val_score = score
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            print(f"  → Best model ({score_name}: {score:.4f})")
        if scheduler is not None:
            old_lr = _current_optimizer_lr(optimizer)
            scheduler.step()
            new_lr = _current_optimizer_lr(optimizer)
            if new_lr != old_lr:
                print(f"  → LR updated: {old_lr:.6g} -> {new_lr:.6g}")

    last_model_path = os.path.join(save_dir, 'last_model.pth')
    torch.save(model.state_dict(), last_model_path)
    print(f"  ✓ Last model saved to {last_model_path}")

    plot_training_curves(
        train_loss=train_loss_list,
        val_loss=val_loss_list,
        train_RMSE=train_RMSE_list,
        val_RMSE=val_RMSE_list,
        train_KGE=train_KGE_list,
        val_KGE=val_KGE_list,
        save_path=os.path.join(save_dir, 'training_curves.png'),
        title_prefix="Salinity",
        loss_label="Salinity MSE",
    )
    return model


def calculate_per_segment_metrics(all_predictions, all_labels, segment_ids, task_name="salinity"):
    """
    Calculate per-segment RMSE and KGE metrics with equal weight per basin.
    """
    num_basins = len(segment_ids)
    num_time_chunks = all_predictions.shape[0] // num_basins

    print(f"\n{'='*70}")
    print(f"  PER-SEGMENT METRICS: {task_name.upper()} (Equal Weight Per Basin)")
    print(f"{'='*70}")

    segment_rmses = []
    segment_kges = []
    segment_info = []

    for basin_idx in range(num_basins):
        basin_id = segment_ids[basin_idx]
        basin_predictions = all_predictions[basin_idx::num_basins, :]
        basin_labels = all_labels[basin_idx::num_basins, :]

        basin_predictions_flat = basin_predictions.flatten()
        basin_labels_flat = basin_labels.flatten()

        valid_mask = ~torch.isnan(basin_labels_flat)
        n_valid = valid_mask.sum().item()

        if n_valid > 0:
            basin_predictions_valid = basin_predictions_flat[valid_mask]
            basin_labels_valid = basin_labels_flat[valid_mask]

            basin_rmse = RMSE(basin_predictions_valid, basin_labels_valid).item()
            basin_kge = KGE(basin_predictions_valid, basin_labels_valid).item()

            segment_rmses.append(basin_rmse)
            segment_kges.append(basin_kge)
            segment_info.append({
                'segment_id': basin_id,
                'n_samples': n_valid,
                'rmse': basin_rmse,
                'kge': basin_kge
            })

            print(f"Segment {basin_id}: RMSE = {basin_rmse:.4f}, KGE = {basin_kge:.4f} (n={n_valid})")
        else:
            print(f"Segment {basin_id}: No valid test data")

    if len(segment_rmses) > 0:
        mean_rmse = np.nanmean(segment_rmses)
        mean_kge = np.nanmean(segment_kges)

        print(f"\n{'='*70}")
        print(f"Mean RMSE across segments: {mean_rmse:.4f}")
        print(f"Mean KGE across segments: {mean_kge:.4f}")
        print(f"Segments evaluated: {len(segment_rmses)}/{num_basins}")
        print(f"{'='*70}")
    else:
        mean_rmse = float('nan')
        mean_kge = float('nan')
        print(f"\n[WARNING] No segments with valid test data")

    return segment_info, mean_rmse, mean_kge


def filter_by_basins(all_predictions, all_labels, all_simulations, segment_ids, exclude_basins):
    if segment_ids is None or not exclude_basins:
        return all_predictions, all_labels, all_simulations, segment_ids

    exclude_set = set(str(b) for b in exclude_basins)
    segment_ids_str = [str(b) for b in segment_ids]
    keep_indices = [i for i, bid in enumerate(segment_ids_str) if bid not in exclude_set]

    if not keep_indices:
        return None, None, None, []

    num_basins = len(segment_ids_str)
    sample_indices = [
        sample_idx for sample_idx in range(all_predictions.shape[0])
        if (sample_idx % num_basins) in keep_indices
    ]

    filtered_predictions = all_predictions[sample_indices]
    filtered_labels = all_labels[sample_indices]
    filtered_simulations = all_simulations[sample_indices]
    filtered_segment_ids = [segment_ids[i] for i in keep_indices]
    return filtered_predictions, filtered_labels, filtered_simulations, filtered_segment_ids


def _build_task_metrics_text(task_name, overall_rmse, overall_kge, segment_info, mean_rmse,
                             mean_kge, segment_ids, filtered_results=None, extra_lines=None):
    lines = []
    lines.append(f"{task_name} Model Performance:")
    lines.append(f"  Test RMSE: {overall_rmse:.4f}")
    lines.append(f"  Test KGE:  {overall_kge:.4f}")

    if extra_lines:
        for line in extra_lines:
            lines.append(str(line))
    lines.append("")

    if segment_ids is not None and len(segment_info) > 0:
        lines.append("Per-Segment Metrics (equal weight per basin):")
        lines.append("=" * 70)
        for info in segment_info:
            lines.append(
                f"Segment {info['segment_id']}: RMSE = {info['rmse']:.4f}, "
                f"KGE = {info['kge']:.4f} (n={info['n_samples']})"
            )
        lines.append("")
        lines.append(f"Mean RMSE across segments: {mean_rmse:.4f}")
        lines.append(f"Mean KGE across segments: {mean_kge:.4f}")
        lines.append(f"Segments evaluated: {len(segment_info)}/{len(segment_ids)}")

    if filtered_results is not None:
        exclude_basins = filtered_results.get("exclude_basins", [])
        lines.append("")
        lines.append(
            f"Filtered Performance (excluding basins: {', '.join(map(str, exclude_basins))})"
        )
        lines.append("=" * 70)
        lines.append(f"  Test RMSE: {filtered_results['test_RMSE']:.4f}")
        lines.append(f"  Test KGE:  {filtered_results['test_KGE']:.4f}")

        if (
            filtered_results["segment_ids"] is not None
            and len(filtered_results["segment_info"]) > 0
        ):
            lines.append("")
            lines.append("Filtered Per-Segment Metrics (equal weight per basin):")
            lines.append("=" * 70)
            for info in filtered_results["segment_info"]:
                lines.append(
                    f"Segment {info['segment_id']}: RMSE = {info['rmse']:.4f}, "
                    f"KGE = {info['kge']:.4f} (n={info['n_samples']})"
                )
            lines.append("")
            lines.append(
                f"Mean RMSE across segments: {filtered_results['mean_rmse']:.4f}"
            )
            lines.append(
                f"Mean KGE across segments: {filtered_results['mean_kge']:.4f}"
            )
            lines.append(
                "Segments evaluated: "
                f"{len(filtered_results['segment_info'])}/{len(filtered_results['segment_ids'])}"
            )

    return "\n".join(lines) + "\n"


def test_model(model, dl_test, save_dir=None, dates=None, segment_ids=None,
               seq_length=365, time_length=None, save_attention=False,
               exclude_basins=None, skip_gamma_per_cell=False,
               pattern_demand_supervision_proxy_channel_indices=None,
               pattern_demand_supervision_proxy_channel_means=None,
               pattern_demand_supervision_proxy_channel_stds=None,
               pattern_demand_supervision_slope_threshold=0.1,
               pattern_demand_supervision_slope_window=30,
               pattern_demand_supervision_min_observations=5,
               pattern_demand_supervision_min_log_proxy_std=0.1):
    print("\n" + "="*50)
    print("  TESTING")
    print("="*50)

    model.eval()
    all_predictions = []
    all_labels = []
    all_simulations = []

    all_attention = []
    all_attention_nobias = []   # attention with the connectivity bias removed (for comparison)
    all_bias = []               # the connectivity bias field itself
    all_pattern_demand = []     # [samples, seq, P], query demand over PATTERN_NAMES
    all_pattern_supply = []     # [samples, seq, cells, P], cell supply over PATTERN_NAMES
    all_pattern_weak_label = [] # [samples, seq], weak-supervision target index
    all_pattern_weak_mask = []  # [samples, seq], True where weak label is valid
    all_pattern_weak_slope = [] # [samples, seq], rolling log(C)-log(Q) slope
    spatial_hw = None
    scaled_gamma_enabled = _has_scaled_gamma(model)
    gamma_diagnostic_mode = "standard"
    all_gamma_alpha = []
    all_gamma_theta = []
    all_gamma_weights = []
    all_gamma_alpha_prior = []
    all_gamma_theta_prior = []
    all_gamma_alpha_ch = []
    all_gamma_theta_ch = []
    all_gamma_weights_ch = []
    all_gamma_alpha_prior_ch = []
    all_gamma_theta_prior_ch = []
    # Per-cell gamma export accumulates ~tens of GB of float32 across all test
    # batches when running on hundreds of basins. Caller can pass
    # skip_gamma_per_cell=True (e.g. for all-basins runs) to omit it; per-
    # channel exports still get written.
    export_gamma_per_cell = (
        not skip_gamma_per_cell
        and scaled_gamma_enabled
        and save_dir is not None
        and segment_ids is not None
        and seq_length is not None
        and time_length is not None
    )
    per_cell_segment_ids = [str(seg) for seg in segment_ids] if segment_ids is not None else []
    per_cell_num_basins = len(per_cell_segment_ids)
    per_cell_num_chunks = (time_length // seq_length) if (time_length is not None and seq_length is not None) else 0
    per_cell_time_steps = per_cell_num_chunks * seq_length
    per_cell_max_samples = per_cell_num_chunks * per_cell_num_basins
    per_cell_sample_cursor = 0
    per_cell_channel_names = None
    per_cell_alpha_sum = {}
    per_cell_theta_sum = {}
    per_cell_lag_sum = {}
    per_cell_count = {}
    per_cell_lag_daily = {}
    per_cell_valid_mask = {}
    per_cell_alpha_prior = {}
    per_cell_theta_prior = {}
    per_cell_flow_z = {}
    pattern_label_channels = list(pattern_demand_supervision_proxy_channel_indices or [])
    pattern_label_means = list(pattern_demand_supervision_proxy_channel_means or [])
    pattern_label_stds = list(pattern_demand_supervision_proxy_channel_stds or [])

    _uses_spatial = getattr(model, "uses_spatial", True)
    with torch.no_grad():
        for batch in dl_test:
            (
                basin_features, spatial_features, conus_mask, labels, simulations, basin_idx,
                dem_features, dem_to_conus
            ) = _unpack_batch(batch)
            basin_features = basin_features.to(device)
            if _uses_spatial:
                spatial_features = spatial_features.to(device)
                conus_mask = conus_mask.to(device)
            labels = labels.to(device)
            if dem_features is not None:
                dem_features = dem_features.to(device)
            if dem_to_conus is not None:
                dem_to_conus = dem_to_conus.to(device)

            # basin_features is [B, seq, 1, F] from the dataset; seq is the basin label length.
            basin_seq_len_for_gamma = basin_features.size(1)

            if scaled_gamma_enabled:
                if export_gamma_per_cell:
                    (
                        gamma_alpha_bt,
                        gamma_theta_bt,
                        gamma_weights_btl,
                        gamma_alpha_btc,
                        gamma_theta_btc,
                        gamma_weights_btcl,
                        gamma_alpha_prior_bt,
                        gamma_theta_prior_bt,
                        gamma_alpha_prior_btc,
                        gamma_theta_prior_btc,
                        gamma_alpha_btnc,
                        gamma_theta_btnc,
                        gamma_weights_btncl,
                        gamma_alpha_prior_bnc,
                        gamma_theta_prior_bnc,
                        gamma_flow_z_bn,
                        gamma_valid_mask_bn,
                    ) = _compute_scaled_gamma_batch_stats(
                        model,
                        spatial_features,
                        conus_mask,
                        return_per_channel=True,
                        dem_features=dem_features,
                        dem_to_conus=dem_to_conus,
                        return_priors=True,
                        return_per_cell=True,
                        basin_seq_len=basin_seq_len_for_gamma,
                    )
                else:
                    (
                        gamma_alpha_bt,
                        gamma_theta_bt,
                        gamma_weights_btl,
                        gamma_alpha_btc,
                        gamma_theta_btc,
                        gamma_weights_btcl,
                        gamma_alpha_prior_bt,
                        gamma_theta_prior_bt,
                        gamma_alpha_prior_btc,
                        gamma_theta_prior_btc,
                    ) = _compute_scaled_gamma_batch_stats(
                        model,
                        spatial_features,
                        conus_mask,
                        return_per_channel=True,
                        dem_features=dem_features,
                        dem_to_conus=dem_to_conus,
                        return_priors=True,
                        basin_seq_len=basin_seq_len_for_gamma,
                    )
                all_gamma_alpha.append(gamma_alpha_bt.cpu())
                all_gamma_theta.append(gamma_theta_bt.cpu())
                all_gamma_weights.append(gamma_weights_btl.cpu())
                all_gamma_alpha_prior.append(gamma_alpha_prior_bt.cpu())
                all_gamma_theta_prior.append(gamma_theta_prior_bt.cpu())
                all_gamma_alpha_ch.append(gamma_alpha_btc.cpu())
                all_gamma_theta_ch.append(gamma_theta_btc.cpu())
                all_gamma_weights_ch.append(gamma_weights_btcl.cpu())
                all_gamma_alpha_prior_ch.append(gamma_alpha_prior_btc.cpu())
                all_gamma_theta_prior_ch.append(gamma_theta_prior_btc.cpu())

                if export_gamma_per_cell:
                    gamma_alpha_btnc_np = gamma_alpha_btnc.cpu().numpy().astype(np.float32)
                    gamma_theta_btnc_np = gamma_theta_btnc.cpu().numpy().astype(np.float32)
                    gamma_weights_btncl_np = gamma_weights_btncl.cpu().numpy().astype(np.float32)
                    gamma_alpha_prior_bnc_np = gamma_alpha_prior_bnc.cpu().numpy().astype(np.float32)
                    gamma_theta_prior_bnc_np = gamma_theta_prior_bnc.cpu().numpy().astype(np.float32)
                    gamma_valid_mask_bn_np = gamma_valid_mask_bn.cpu().numpy().astype(bool)
                    gamma_flow_z_bn_np = None
                    if gamma_flow_z_bn is not None:
                        gamma_flow_z_bn_np = gamma_flow_z_bn.cpu().numpy().astype(np.float32)

                    batch_size = gamma_alpha_btnc_np.shape[0]
                    seq_len = gamma_alpha_btnc_np.shape[1]
                    num_cells = gamma_alpha_btnc_np.shape[2]
                    num_channels = gamma_alpha_btnc_np.shape[3]
                    history_length = gamma_weights_btncl_np.shape[-1]

                    if per_cell_channel_names is None:
                        per_cell_channel_names = _infer_spatial_channel_names(
                            dl_test.dataset, num_channels
                        )

                    for local_idx in range(batch_size):
                        sample_idx = per_cell_sample_cursor + local_idx
                        if sample_idx >= per_cell_max_samples:
                            continue
                        basin_pos = sample_idx % per_cell_num_basins
                        chunk_idx = sample_idx // per_cell_num_basins
                        t0 = chunk_idx * seq_length
                        t1 = t0 + seq_len
                        seg = per_cell_segment_ids[basin_pos]

                        if seg not in per_cell_lag_daily:
                            per_cell_lag_daily[seg] = np.full(
                                (per_cell_time_steps, num_cells, num_channels, history_length),
                                np.nan,
                                dtype=np.float32
                            )
                            per_cell_alpha_sum[seg] = np.zeros((num_cells, num_channels), dtype=np.float32)
                            per_cell_theta_sum[seg] = np.zeros((num_cells, num_channels), dtype=np.float32)
                            per_cell_lag_sum[seg] = np.zeros(
                                (num_cells, num_channels, history_length), dtype=np.float32
                            )
                            per_cell_count[seg] = 0
                            per_cell_valid_mask[seg] = None
                            per_cell_alpha_prior[seg] = None
                            per_cell_theta_prior[seg] = None
                            per_cell_flow_z[seg] = None

                        per_cell_lag_daily[seg][t0:t1, :, :, :] = gamma_weights_btncl_np[local_idx]
                        per_cell_alpha_sum[seg] += gamma_alpha_btnc_np[local_idx].sum(axis=0)
                        per_cell_theta_sum[seg] += gamma_theta_btnc_np[local_idx].sum(axis=0)
                        per_cell_lag_sum[seg] += gamma_weights_btncl_np[local_idx].sum(axis=0)
                        per_cell_count[seg] += seq_len

                        if per_cell_valid_mask[seg] is None:
                            per_cell_valid_mask[seg] = gamma_valid_mask_bn_np[local_idx]
                        if per_cell_alpha_prior[seg] is None:
                            per_cell_alpha_prior[seg] = gamma_alpha_prior_bnc_np[local_idx]
                        if per_cell_theta_prior[seg] is None:
                            per_cell_theta_prior[seg] = gamma_theta_prior_bnc_np[local_idx]
                        if gamma_flow_z_bn_np is not None and per_cell_flow_z[seg] is None:
                            per_cell_flow_z[seg] = gamma_flow_z_bn_np[local_idx]

                    per_cell_sample_cursor += batch_size

            if save_attention and hasattr(model, "predict_sequence_with_attention"):
                if getattr(model, "enable_hydro_connectivity_bias", False):
                    # Save both the biased attention and the attention with the bias
                    # removed, plus the bias field, for later visualization.
                    return_patterns = getattr(model, "attention_bias_type", None) == "pattern"
                    if return_patterns:
                        (
                            predictions,
                            attention,
                            bias,
                            attention_nobias,
                            pattern_demand,
                            pattern_supply,
                        ) = _predict_sequence_with_attention(
                            model, basin_features, spatial_features, conus_mask,
                            dem_features=dem_features, dem_to_conus=dem_to_conus,
                            return_bias=True, return_nobias=True, return_patterns=True,
                        )
                        all_pattern_demand.append(pattern_demand.cpu())
                        all_pattern_supply.append(pattern_supply.cpu())
                        if pattern_label_channels:
                            weak_label, weak_mask, weak_slope = _build_cq_slope_pattern_demand_targets(
                                labels=labels,
                                spatial_features=spatial_features,
                                conus_mask=conus_mask,
                                proxy_channel_indices=pattern_label_channels,
                                proxy_channel_means=pattern_label_means,
                                proxy_channel_stds=pattern_label_stds,
                                slope_threshold=pattern_demand_supervision_slope_threshold,
                                slope_window=pattern_demand_supervision_slope_window,
                                min_observations=pattern_demand_supervision_min_observations,
                                min_log_proxy_std=pattern_demand_supervision_min_log_proxy_std,
                            )
                            all_pattern_weak_label.append(weak_label.cpu())
                            all_pattern_weak_mask.append(weak_mask.cpu())
                            all_pattern_weak_slope.append(weak_slope.cpu())
                    else:
                        predictions, attention, bias, attention_nobias = _predict_sequence_with_attention(
                            model, basin_features, spatial_features, conus_mask,
                            dem_features=dem_features, dem_to_conus=dem_to_conus,
                            return_bias=True, return_nobias=True,
                        )
                    all_attention_nobias.append(attention_nobias.cpu())
                    all_bias.append(bias.cpu())
                else:
                    predictions, attention = _predict_sequence_with_attention(
                        model, basin_features, spatial_features, conus_mask,
                        dem_features=dem_features, dem_to_conus=dem_to_conus,
                    )
                all_attention.append(attention.cpu())
                if spatial_hw is None:
                    spatial_hw = spatial_features.shape[-2:]
            else:
                predictions = _predict_sequence(
                    model,
                    basin_features,
                    spatial_features,
                    conus_mask,
                    dem_features=dem_features,
                    dem_to_conus=dem_to_conus,
                )
            predictions = predictions.squeeze(-1)  # [batch, seq]
            labels = labels.squeeze(-1)  # [batch, seq]
            simulations = simulations.squeeze(-1)

            all_predictions.append(predictions.cpu())
            all_labels.append(labels.cpu())
            all_simulations.append(simulations.cpu())

    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_simulations = torch.cat(all_simulations, dim=0)
    if all_attention:
        all_attention = torch.cat(all_attention, dim=0)
    if all_attention_nobias:
        all_attention_nobias = torch.cat(all_attention_nobias, dim=0)
    if all_bias:
        all_bias = torch.cat(all_bias, dim=0)
    if all_pattern_demand:
        all_pattern_demand = torch.cat(all_pattern_demand, dim=0)
    if all_pattern_supply:
        all_pattern_supply = torch.cat(all_pattern_supply, dim=0)
    if all_pattern_weak_label:
        all_pattern_weak_label = torch.cat(all_pattern_weak_label, dim=0)
    if all_pattern_weak_mask:
        all_pattern_weak_mask = torch.cat(all_pattern_weak_mask, dim=0)
    if all_pattern_weak_slope:
        all_pattern_weak_slope = torch.cat(all_pattern_weak_slope, dim=0)
    if scaled_gamma_enabled and len(all_gamma_alpha) > 0:
        all_gamma_alpha = torch.cat(all_gamma_alpha, dim=0)      # [samples, seq]
        all_gamma_theta = torch.cat(all_gamma_theta, dim=0)      # [samples, seq]
        all_gamma_weights = torch.cat(all_gamma_weights, dim=0)  # [samples, seq, lag]
        all_gamma_alpha_prior = torch.cat(all_gamma_alpha_prior, dim=0)      # [samples, seq]
        all_gamma_theta_prior = torch.cat(all_gamma_theta_prior, dim=0)      # [samples, seq]
        all_gamma_alpha_ch = torch.cat(all_gamma_alpha_ch, dim=0)      # [samples, seq, ch]
        all_gamma_theta_ch = torch.cat(all_gamma_theta_ch, dim=0)      # [samples, seq, ch]
        all_gamma_weights_ch = torch.cat(all_gamma_weights_ch, dim=0)  # [samples, seq, ch, lag]
        all_gamma_alpha_prior_ch = torch.cat(all_gamma_alpha_prior_ch, dim=0)      # [samples, seq, ch]
        all_gamma_theta_prior_ch = torch.cat(all_gamma_theta_prior_ch, dim=0)      # [samples, seq, ch]
    else:
        all_gamma_alpha = None
        all_gamma_theta = None
        all_gamma_weights = None
        all_gamma_alpha_prior = None
        all_gamma_theta_prior = None
        all_gamma_alpha_ch = None
        all_gamma_theta_ch = None
        all_gamma_weights_ch = None
        all_gamma_alpha_prior_ch = None
        all_gamma_theta_prior_ch = None

    test_RMSE_overall = RMSE(all_predictions, all_labels)
    test_KGE_overall = KGE(all_predictions, all_labels)
    print(f"\nModel Performance:")
    print(f"  Test RMSE: {test_RMSE_overall:.4f}")
    print(f"  Test KGE:  {test_KGE_overall:.4f}")
    if all_gamma_alpha is not None:
        lag_axis = torch.arange(all_gamma_weights.shape[-1], dtype=all_gamma_weights.dtype)
        gamma_expected_lag = (all_gamma_weights * lag_axis.view(1, 1, -1)).sum(dim=-1)
        print(f"  Gamma diagnostic mode: {gamma_diagnostic_mode}")
        print(f"  Gamma alpha (mean): {all_gamma_alpha.mean().item():.4f}")
        print(f"  Gamma theta (mean): {all_gamma_theta.mean().item():.4f}")
        if all_gamma_alpha_prior is not None and all_gamma_theta_prior is not None:
            print(f"  Gamma alpha prior (mean): {torch.nanmean(all_gamma_alpha_prior).item():.4f}")
            print(f"  Gamma theta prior (mean): {torch.nanmean(all_gamma_theta_prior).item():.4f}")
        print(f"  Gamma expected lag (mean): {gamma_expected_lag.mean().item():.4f}")
        alpha_prior_scale, theta_prior_scale = _get_scaled_gamma_prior_scales(model)
        if alpha_prior_scale is not None or theta_prior_scale is not None:
            alpha_scale_str = "None" if alpha_prior_scale is None else f"{alpha_prior_scale:.4f}"
            theta_scale_str = "None" if theta_prior_scale is None else f"{theta_prior_scale:.4f}"
            print(f"  Gamma prior scales: alpha_scale={alpha_scale_str}, theta_scale={theta_scale_str}")
    channel_names = None
    if all_gamma_alpha_ch is not None:
        channel_names = _infer_spatial_channel_names(dl_test.dataset, all_gamma_alpha_ch.shape[-1])
        lag_axis_ch = torch.arange(
            all_gamma_weights_ch.shape[-1], dtype=all_gamma_weights_ch.dtype
        )
        gamma_expected_lag_ch = (
            all_gamma_weights_ch * lag_axis_ch.view(1, 1, 1, -1)
        ).sum(dim=-1)  # [samples, seq, ch]
        print("  Gamma per-channel expected lag (mean):")
        for ci, cname in enumerate(channel_names):
            print(f"    {cname}: {gamma_expected_lag_ch[..., ci].mean().item():.4f}")

    if segment_ids is not None:
        segment_info, mean_rmse, mean_kge = calculate_per_segment_metrics(
            all_predictions, all_labels, segment_ids, task_name="salinity"
        )
    else:
        mean_rmse = test_RMSE_overall.item()
        mean_kge = test_KGE_overall.item()
        segment_info = []

    filtered_results = None
    if exclude_basins:
        filtered = filter_by_basins(
            all_predictions, all_labels, all_simulations, segment_ids, exclude_basins
        )
        f_preds, f_labels, f_sims, f_segment_ids = filtered
        if f_preds is not None:
            f_test_RMSE = RMSE(f_preds, f_labels)
            f_test_KGE = KGE(f_preds, f_labels)

            if f_segment_ids is not None:
                f_segment_info, f_mean_rmse, f_mean_kge = calculate_per_segment_metrics(
                    f_preds, f_labels, f_segment_ids, task_name="salinity-filtered"
                )
            else:
                f_mean_rmse = f_test_RMSE.item()
                f_mean_kge = f_test_KGE.item()
                f_segment_info = []

            filtered_results = {
                "segment_ids": f_segment_ids,
                "test_RMSE": f_test_RMSE,
                "test_KGE": f_test_KGE,
                "segment_info": f_segment_info,
                "mean_rmse": f_mean_rmse,
                "mean_kge": f_mean_kge,
                "exclude_basins": exclude_basins,
            }

            print(f"\nFiltered Salinity Performance (excluding basins: {', '.join(map(str, exclude_basins))})")
            print(f"  Test RMSE: {f_test_RMSE:.4f}")
            print(f"  Test KGE:  {f_test_KGE:.4f}")

    if save_dir:
        salinity_extra_lines = None
        if all_gamma_alpha is not None:
            lag_axis = torch.arange(all_gamma_weights.shape[-1], dtype=all_gamma_weights.dtype)
            gamma_expected_lag = (all_gamma_weights * lag_axis.view(1, 1, -1)).sum(dim=-1)
            alpha_prior_scale, theta_prior_scale = _get_scaled_gamma_prior_scales(model)
            alpha_scale_str = "None" if alpha_prior_scale is None else f"{alpha_prior_scale:.6f}"
            theta_scale_str = "None" if theta_prior_scale is None else f"{theta_prior_scale:.6f}"
            salinity_extra_lines = [
                f"  Gamma diagnostic mode: {gamma_diagnostic_mode}",
                f"  Gamma alpha (mean): {all_gamma_alpha.mean().item():.4f}",
                f"  Gamma theta (mean): {all_gamma_theta.mean().item():.4f}",
            ]
            if all_gamma_alpha_prior is not None and all_gamma_theta_prior is not None:
                salinity_extra_lines.append(
                    f"  Gamma alpha prior (mean): {torch.nanmean(all_gamma_alpha_prior).item():.4f}"
                )
                salinity_extra_lines.append(
                    f"  Gamma theta prior (mean): {torch.nanmean(all_gamma_theta_prior).item():.4f}"
                )
            salinity_extra_lines.extend(
                [
                    f"  Gamma expected lag (mean): {gamma_expected_lag.mean().item():.4f}",
                    f"  Gamma prior scales: alpha_scale={alpha_scale_str}, theta_scale={theta_scale_str}",
                ]
            )

        salinity_metrics_text = _build_task_metrics_text(
            task_name="Salinity",
            overall_rmse=test_RMSE_overall,
            overall_kge=test_KGE_overall,
            segment_info=segment_info,
            mean_rmse=mean_rmse,
            mean_kge=mean_kge,
            segment_ids=segment_ids,
            filtered_results=filtered_results,
            extra_lines=salinity_extra_lines,
        )
        salinity_metrics_file = os.path.join(save_dir, "salinity_test_metrics.txt")
        with open(salinity_metrics_file, "w") as f:
            f.write(salinity_metrics_text)

        print(f"\n✓ Salinity metrics saved to {salinity_metrics_file}")
        alpha_prior_scale, theta_prior_scale = _get_scaled_gamma_prior_scales(model)
        if alpha_prior_scale is not None or theta_prior_scale is not None:
            scale_path = os.path.join(save_dir, "gamma_prior_scales.csv")
            pd.DataFrame([
                {
                    "alpha_prior_scale": alpha_prior_scale,
                    "theta_prior_scale": theta_prior_scale,
                }
            ]).to_csv(scale_path, index=False)
            print(f"\n✓ Gamma prior scales saved to {scale_path}")

        plot_predictions_vs_observations(
            predictions=all_predictions,
            labels=all_labels,
            simulations=all_simulations,
            save_dir=save_dir,
            dates=dates,
            segment_ids=segment_ids,
            seq_length=seq_length,
            time_length=time_length,
            num_plots=10,
            series_name="salinity",
            y_label="Salinity",
            plot_subdir="pred_plots",
        )
        if dates is not None and segment_ids is not None:
            save_pred_label_csv(
                predictions=all_predictions,
                labels=all_labels,
                dates=dates,
                segment_ids=segment_ids,
                seq_length=seq_length,
                time_length=time_length,
                save_dir=save_dir,
                simulations=all_simulations,
                file_name="pred_label.csv",
            )
        if all_gamma_alpha is not None and dates is not None and segment_ids is not None:
            save_gamma_params_csv(
                alpha=all_gamma_alpha,
                theta=all_gamma_theta,
                lag_weights=all_gamma_weights,
                alpha_prior=all_gamma_alpha_prior,
                theta_prior=all_gamma_theta_prior,
                dates=dates,
                segment_ids=segment_ids,
                seq_length=seq_length,
                time_length=time_length,
                save_dir=save_dir
            )
        if all_gamma_alpha_ch is not None and dates is not None and segment_ids is not None:
            save_gamma_params_per_channel_csv(
                alpha=all_gamma_alpha_ch,
                theta=all_gamma_theta_ch,
                lag_weights=all_gamma_weights_ch,
                alpha_prior=all_gamma_alpha_prior_ch,
                theta_prior=all_gamma_theta_prior_ch,
                channel_names=channel_names,
                dates=dates,
                segment_ids=segment_ids,
                seq_length=seq_length,
                time_length=time_length,
                save_dir=save_dir
            )
        if save_attention and len(all_attention) > 0 and spatial_hw is not None:
            attn_path = os.path.join(save_dir, "conus_attention.npz")
            save_kwargs = dict(
                attention=all_attention.numpy(),
                grid_h=spatial_hw[0],
                grid_w=spatial_hw[1],
                dates=dates,
                segment_ids=segment_ids,
                seq_length=seq_length,
                time_length=time_length,
                gamma_diagnostic_mode=np.asarray(gamma_diagnostic_mode),
            )
            # When the connectivity bias is active, also save the no-bias attention
            # and the bias field so visualization can compare with/without bias.
            if len(all_attention_nobias) > 0:
                save_kwargs["attention_nobias"] = all_attention_nobias.numpy()
            if len(all_bias) > 0:
                save_kwargs["bias"] = all_bias.numpy()
            if len(all_pattern_demand) > 0:
                save_kwargs["pattern_demand"] = all_pattern_demand.numpy()
                save_kwargs["pattern_supply"] = all_pattern_supply.numpy()
                save_kwargs["pattern_names"] = np.asarray(PATTERN_NAMES)
                if len(all_pattern_weak_label) > 0:
                    save_kwargs["pattern_weak_label"] = all_pattern_weak_label.numpy()
                    save_kwargs["pattern_weak_label_mask"] = all_pattern_weak_mask.numpy()
                    save_kwargs["pattern_weak_slope"] = all_pattern_weak_slope.numpy()
                    save_kwargs["pattern_weak_label_names"] = np.asarray(PATTERN_NAMES)
            np.savez_compressed(attn_path, **save_kwargs)
            if len(all_pattern_demand) > 0 and dates is not None and segment_ids is not None:
                weak_label = all_pattern_weak_label if len(all_pattern_weak_label) > 0 else None
                weak_mask = all_pattern_weak_mask if len(all_pattern_weak_mask) > 0 else None
                weak_slope = all_pattern_weak_slope if len(all_pattern_weak_slope) > 0 else None
                save_pattern_demand_csv(
                    pattern_demand=all_pattern_demand,
                    pattern_names=PATTERN_NAMES,
                    dates=dates,
                    segment_ids=segment_ids,
                    seq_length=seq_length,
                    time_length=time_length,
                    save_dir=save_dir,
                    weak_label=weak_label,
                    weak_label_mask=weak_mask,
                    weak_slope=weak_slope,
                )
            extra_parts = []
            if len(all_bias) > 0:
                extra_parts.append("no-bias attention & bias field")
            if len(all_pattern_demand) > 0:
                extra_parts.append("pattern demand/supply")
            extra = f" (+ {', '.join(extra_parts)})" if extra_parts else ""
            print(f"\n✓ CONUS attention saved to {attn_path}{extra}")
        if all_gamma_alpha is not None:
            gamma_npz_path = os.path.join(save_dir, "gamma_params.npz")
            lag_axis_np = np.arange(all_gamma_weights.shape[-1], dtype=np.float32)
            expected_lag_np = (all_gamma_weights.numpy() * lag_axis_np[None, None, :]).sum(axis=-1)
            peak_lag_np = np.argmax(all_gamma_weights.numpy(), axis=-1)
            gamma_npz = dict(
                alpha=all_gamma_alpha.numpy(),
                theta=all_gamma_theta.numpy(),
                lag_weights=all_gamma_weights.numpy(),
                expected_lag=expected_lag_np,
                peak_lag_day=peak_lag_np,
                lag_days=lag_axis_np,
                dates=dates,
                segment_ids=segment_ids,
                seq_length=seq_length,
                time_length=time_length,
                gamma_diagnostic_mode=np.asarray(gamma_diagnostic_mode),
            )
            if all_gamma_alpha_prior is not None:
                gamma_npz["alpha_prior"] = all_gamma_alpha_prior.numpy()
            if all_gamma_theta_prior is not None:
                gamma_npz["theta_prior"] = all_gamma_theta_prior.numpy()
            alpha_prior_scale, theta_prior_scale = _get_scaled_gamma_prior_scales(model)
            if alpha_prior_scale is not None:
                gamma_npz["alpha_prior_scale"] = np.float32(alpha_prior_scale)
            if theta_prior_scale is not None:
                gamma_npz["theta_prior_scale"] = np.float32(theta_prior_scale)
            np.savez_compressed(gamma_npz_path, **gamma_npz)
            print(f"\n✓ Gamma params saved to {gamma_npz_path}")
        if all_gamma_alpha_ch is not None:
            gamma_ch_npz_path = os.path.join(save_dir, "gamma_params_per_channel.npz")
            lag_axis_ch_np = np.arange(all_gamma_weights_ch.shape[-1], dtype=np.float32)
            expected_lag_ch_np = (
                all_gamma_weights_ch.numpy() * lag_axis_ch_np[None, None, None, :]
            ).sum(axis=-1)
            peak_lag_ch_np = np.argmax(all_gamma_weights_ch.numpy(), axis=-1)
            gamma_ch_npz = dict(
                alpha=all_gamma_alpha_ch.numpy(),
                theta=all_gamma_theta_ch.numpy(),
                lag_weights=all_gamma_weights_ch.numpy(),
                expected_lag=expected_lag_ch_np,
                peak_lag_day=peak_lag_ch_np,
                lag_days=lag_axis_ch_np,
                channel_names=np.asarray(channel_names),
                dates=dates,
                segment_ids=segment_ids,
                seq_length=seq_length,
                time_length=time_length
            )
            if all_gamma_alpha_prior_ch is not None:
                gamma_ch_npz["alpha_prior"] = all_gamma_alpha_prior_ch.numpy()
            if all_gamma_theta_prior_ch is not None:
                gamma_ch_npz["theta_prior"] = all_gamma_theta_prior_ch.numpy()
            alpha_prior_scale, theta_prior_scale = _get_scaled_gamma_prior_scales(model)
            if alpha_prior_scale is not None:
                gamma_ch_npz["alpha_prior_scale"] = np.float32(alpha_prior_scale)
            if theta_prior_scale is not None:
                gamma_ch_npz["theta_prior_scale"] = np.float32(theta_prior_scale)
            np.savez_compressed(gamma_ch_npz_path, **gamma_ch_npz)
            print(f"\n✓ Gamma per-channel params saved to {gamma_ch_npz_path}")
        if export_gamma_per_cell and len(per_cell_lag_daily) > 0 and per_cell_channel_names is not None:
            per_cell_npz = dict(
                segment_ids=np.asarray(
                    [seg for seg in per_cell_segment_ids if seg in per_cell_lag_daily]
                ),
                channel_names=np.asarray(per_cell_channel_names),
                gamma_diagnostic_mode=np.asarray(gamma_diagnostic_mode),
            )
            per_cell_daily_npz = dict(
                segment_ids=np.asarray(
                    [seg for seg in per_cell_segment_ids if seg in per_cell_lag_daily]
                ),
                channel_names=np.asarray(per_cell_channel_names),
                dates=dates,
                gamma_diagnostic_mode=np.asarray(gamma_diagnostic_mode),
            )

            for seg in per_cell_segment_ids:
                if seg not in per_cell_lag_daily:
                    continue
                lag_daily_seg = per_cell_lag_daily[seg].astype(np.float32)
                count_seg = int(per_cell_count.get(seg, 0))
                if count_seg <= 0:
                    continue

                alpha_mean_seg = (per_cell_alpha_sum[seg] / float(count_seg)).astype(np.float32)
                theta_mean_seg = (per_cell_theta_sum[seg] / float(count_seg)).astype(np.float32)
                lag_mean_seg = (per_cell_lag_sum[seg] / float(count_seg)).astype(np.float32)
                valid_mask_seg = per_cell_valid_mask.get(seg)
                if valid_mask_seg is None:
                    valid_mask_seg = np.ones(alpha_mean_seg.shape[0], dtype=bool)
                alpha_prior_seg = per_cell_alpha_prior.get(seg)
                if alpha_prior_seg is None:
                    alpha_prior_seg = np.zeros_like(alpha_mean_seg, dtype=np.float32)
                theta_prior_seg = per_cell_theta_prior.get(seg)
                if theta_prior_seg is None:
                    theta_prior_seg = np.zeros_like(theta_mean_seg, dtype=np.float32)
                flow_z_seg = per_cell_flow_z.get(seg)
                if flow_z_seg is None:
                    flow_z_seg = np.zeros(alpha_mean_seg.shape[0], dtype=np.float32)

                per_cell_npz[f"{seg}_alpha_mean"] = alpha_mean_seg
                per_cell_npz[f"{seg}_theta_mean"] = theta_mean_seg
                per_cell_npz[f"{seg}_lag_weights_mean"] = lag_mean_seg
                per_cell_npz[f"{seg}_valid_mask"] = valid_mask_seg.astype(bool)
                per_cell_npz[f"{seg}_alpha_prior"] = alpha_prior_seg.astype(np.float32)
                per_cell_npz[f"{seg}_theta_prior"] = theta_prior_seg.astype(np.float32)
                per_cell_npz[f"{seg}_flow_z"] = flow_z_seg.astype(np.float32)

                per_cell_daily_npz[f"{seg}_lag_weights_daily"] = lag_daily_seg
                per_cell_daily_npz[f"{seg}_valid_mask"] = valid_mask_seg.astype(bool)

            per_cell_path = os.path.join(save_dir, "gamma_per_cell.npz")
            per_cell_daily_path = os.path.join(save_dir, "gamma_per_cell_daily.npz")
            np.savez_compressed(per_cell_path, **per_cell_npz)
            np.savez_compressed(per_cell_daily_path, **per_cell_daily_npz)
            print(f"\n✓ Per-cell gamma params saved to {per_cell_path}")
            print(f"\n✓ Per-cell daily gamma weights saved to {per_cell_daily_path}")

def plot_predictions_vs_observations(predictions, labels, simulations, save_dir, dates=None, segment_ids=None,
                                     seq_length=365, time_length=None, num_plots=10,
                                     series_name="salinity", y_label="Salinity", plot_subdir="pred_plots"):
    print(f"\n{'='*50}")
    print(f"  PLOTTING {series_name.upper()} PREDICTIONS VS OBSERVATIONS")
    print(f"{'='*50}")

    predictions_np = predictions.cpu().numpy()
    labels_np = labels.cpu().numpy()

    valid_counts = np.sum(~np.isnan(labels_np), axis=1)
    valid_threshold = 1
    valid_samples = np.where(valid_counts >= valid_threshold)[0]

    if len(valid_samples) == 0:
        print("[WARNING] Not enough samples with sufficient observations found for plotting")
        return

    num_to_plot = min(int(num_plots), len(valid_samples)) if num_plots is not None else len(valid_samples)
    if num_to_plot <= 0:
        print("[WARNING] num_plots <= 0; skipping prediction plots")
        return
    samples_to_plot = valid_samples[:num_to_plot]

    print(f"Plotting {num_to_plot} basin time series with observations:")

    num_complete_chunks = time_length // seq_length if time_length else 1
    num_basins = len(segment_ids) if segment_ids is not None else 1

    plot_dir = None
    if save_dir:
        plot_dir = os.path.join(save_dir, plot_subdir)
        os.makedirs(plot_dir, exist_ok=True)

    for sample_idx in samples_to_plot:
        time_chunk_idx = sample_idx // num_basins
        basin_idx = sample_idx % num_basins
        basin_id = segment_ids[basin_idx] if segment_ids is not None else basin_idx

        pred_chunk = predictions_np[sample_idx, :]
        label_chunk = labels_np[sample_idx, :]
        actual_length = len(pred_chunk)

        if dates is not None and time_length is not None:
            start_idx = time_chunk_idx * seq_length
            end_idx = start_idx + actual_length
            time_axis = dates[start_idx:end_idx]
        else:
            time_axis = np.arange(actual_length)

        plt.figure(figsize=(10, 4))
        plt.plot(time_axis, label_chunk, 'ro', label='Observation', markersize=3, alpha=0.7)
        plt.plot(time_axis, pred_chunk, label='Prediction', color='tab:blue', linewidth=1)
        plt.title(f'Basin {basin_id} | Chunk {time_chunk_idx+1}/{num_complete_chunks}')
        plt.xlabel('Time')
        plt.ylabel(y_label)
        plt.legend()
        plt.grid(True, alpha=0.3)

        if plot_dir:
            fname = os.path.join(plot_dir, f'pred_vs_obs_basin_{basin_id}_chunk_{time_chunk_idx+1}.png')
            plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()


def save_pred_label_csv(predictions, labels, dates, segment_ids, seq_length,
                        time_length, save_dir, simulations=None, file_name="pred_label.csv"):
    num_basins = len(segment_ids)
    seq_len = predictions.shape[1]
    num_samples = predictions.shape[0]
    if time_length is None:
        time_length = len(dates)

    rows = []
    for sample_idx in range(num_samples):
        time_chunk_idx = sample_idx // num_basins
        basin_idx = sample_idx % num_basins
        start_idx = time_chunk_idx * seq_length
        for t in range(seq_len):
            date_idx = start_idx + t
            if date_idx >= time_length:
                continue
            row = {
                'segment_id': segment_ids[basin_idx],
                'date': str(dates[date_idx]),
                'prediction': float(predictions[sample_idx, t]),
                'label': float(labels[sample_idx, t])
            }
            if simulations is not None:
                row['simulation'] = float(simulations[sample_idx, t])
            rows.append(row)

    pred_label_path = os.path.join(save_dir, file_name)
    pd.DataFrame(rows).to_csv(pred_label_path, index=False)
    print(f"\n✓ Predictions/labels saved to {pred_label_path}")


def save_pattern_demand_csv(pattern_demand, pattern_names, dates, segment_ids, seq_length,
                            time_length, save_dir, file_name="pattern_demand_timeseries.csv",
                            weak_label=None, weak_label_mask=None, weak_slope=None):
    """Save labeled pattern-demand probabilities for time-series visualization."""
    num_basins = len(segment_ids)
    seq_len = pattern_demand.shape[1]
    num_samples = pattern_demand.shape[0]
    if time_length is None:
        time_length = len(dates)

    pattern_names = [str(name) for name in pattern_names]
    if len(pattern_names) != pattern_demand.shape[-1]:
        raise ValueError(
            f"pattern_names has {len(pattern_names)} labels, "
            f"but pattern_demand has {pattern_demand.shape[-1]} channels."
        )
    if weak_label is not None and weak_label.shape[:2] != pattern_demand.shape[:2]:
        raise ValueError(
            f"weak_label shape {tuple(weak_label.shape)} does not match "
            f"pattern_demand sample/time shape {tuple(pattern_demand.shape[:2])}."
        )
    if weak_label_mask is not None and weak_label_mask.shape[:2] != pattern_demand.shape[:2]:
        raise ValueError(
            f"weak_label_mask shape {tuple(weak_label_mask.shape)} does not match "
            f"pattern_demand sample/time shape {tuple(pattern_demand.shape[:2])}."
        )
    if weak_slope is not None and weak_slope.shape[:2] != pattern_demand.shape[:2]:
        raise ValueError(
            f"weak_slope shape {tuple(weak_slope.shape)} does not match "
            f"pattern_demand sample/time shape {tuple(pattern_demand.shape[:2])}."
        )

    rows = []
    for sample_idx in range(num_samples):
        time_chunk_idx = sample_idx // num_basins
        basin_idx = sample_idx % num_basins
        start_idx = time_chunk_idx * seq_length
        for t in range(seq_len):
            date_idx = start_idx + t
            if date_idx >= time_length:
                continue
            probs = pattern_demand[sample_idx, t]
            dominant_idx = int(torch.argmax(probs).item())
            row = {
                "segment_id": segment_ids[basin_idx],
                "date": str(dates[date_idx]),
                "dominant_pattern": pattern_names[dominant_idx],
                "dominant_probability": float(probs[dominant_idx]),
            }
            if weak_label is not None and weak_label_mask is not None:
                label_valid = bool(weak_label_mask[sample_idx, t].item())
                label_idx = int(weak_label[sample_idx, t].item()) if label_valid else -1
                row["weak_label_available"] = label_valid
                row["weak_label_index"] = label_idx
                row["weak_label"] = pattern_names[label_idx] if label_valid else ""
                if weak_slope is not None:
                    row["weak_label_slope"] = (
                        float(weak_slope[sample_idx, t]) if label_valid else float("nan")
                    )
            for pattern_idx, pattern_name in enumerate(pattern_names):
                row[f"demand_{pattern_name}"] = float(probs[pattern_idx])
            rows.append(row)

    demand_path = os.path.join(save_dir, file_name)
    pd.DataFrame(rows).to_csv(demand_path, index=False)
    print(f"\n✓ Pattern demand timeseries saved to {demand_path}")


def save_gamma_params_csv(alpha, theta, lag_weights, dates, segment_ids, seq_length,
                          time_length, save_dir, alpha_prior=None, theta_prior=None):
    """
    Save scaled-gamma parameter diagnostics.
    Args:
        alpha: [num_samples, seq]
        theta: [num_samples, seq]
        lag_weights: [num_samples, seq, lag_len]
    """
    segment_ids_norm = [_normalize_basin_id(seg) for seg in segment_ids]
    num_basins = len(segment_ids_norm)
    num_samples, seq_len = alpha.shape
    lag_len = lag_weights.shape[-1]
    if time_length is None:
        time_length = len(dates)

    alpha_np = alpha.detach().cpu().numpy()
    theta_np = theta.detach().cpu().numpy()
    lag_weights_np = lag_weights.detach().cpu().numpy()
    alpha_prior_np = None if alpha_prior is None else alpha_prior.detach().cpu().numpy()
    theta_prior_np = None if theta_prior is None else theta_prior.detach().cpu().numpy()
    lag_axis = np.arange(lag_len, dtype=np.float32)
    expected_lag_np = (lag_weights_np * lag_axis[None, None, :]).sum(axis=-1)
    peak_lag_np = np.argmax(lag_weights_np, axis=-1)

    rows = []
    for sample_idx in range(num_samples):
        time_chunk_idx = sample_idx // num_basins
        basin_idx = sample_idx % num_basins
        start_idx = time_chunk_idx * seq_length
        for t in range(seq_len):
            date_idx = start_idx + t
            if date_idx >= time_length:
                continue
            row = {
                'segment_id': segment_ids_norm[basin_idx],
                'date': str(dates[date_idx]),
                'alpha': float(alpha_np[sample_idx, t]),
                'theta': float(theta_np[sample_idx, t]),
                'expected_lag': float(expected_lag_np[sample_idx, t]),
                'peak_lag_day': int(peak_lag_np[sample_idx, t]),
            }
            if alpha_prior_np is not None:
                row['alpha_prior'] = float(alpha_prior_np[sample_idx, t])
            if theta_prior_np is not None:
                row['theta_prior'] = float(theta_prior_np[sample_idx, t])
            rows.append(row)

    ts_df = pd.DataFrame(rows)
    gamma_ts_path = os.path.join(save_dir, 'gamma_params_timeseries.csv')
    ts_df.to_csv(gamma_ts_path, index=False)
    print(f"\n✓ Gamma timeseries saved to {gamma_ts_path}")

    summary_rows = []
    for basin_idx in range(num_basins):
        basin_id = segment_ids_norm[basin_idx]
        basin_samples = slice(basin_idx, num_samples, num_basins)
        basin_alpha = alpha_np[basin_samples, :].reshape(-1)
        basin_theta = theta_np[basin_samples, :].reshape(-1)
        basin_expected_lag = expected_lag_np[basin_samples, :].reshape(-1)
        basin_weights = lag_weights_np[basin_samples, :, :].reshape(-1, lag_len)
        mean_curve = basin_weights.mean(axis=0)
        row = {
            'segment_id': basin_id,
            'alpha_mean': float(np.mean(basin_alpha)),
            'alpha_std': float(np.std(basin_alpha)),
            'theta_mean': float(np.mean(basin_theta)),
            'theta_std': float(np.std(basin_theta)),
            'expected_lag_mean': float(np.mean(basin_expected_lag)),
            'expected_lag_std': float(np.std(basin_expected_lag)),
            'peak_lag_day': int(np.argmax(mean_curve)),
            'peak_weight': float(np.max(mean_curve)),
        }
        if alpha_prior_np is not None:
            basin_alpha_prior = alpha_prior_np[basin_samples, :].reshape(-1)
            row['alpha_prior_mean'] = float(np.nanmean(basin_alpha_prior))
            row['alpha_prior_std'] = float(np.nanstd(basin_alpha_prior))
        if theta_prior_np is not None:
            basin_theta_prior = theta_prior_np[basin_samples, :].reshape(-1)
            row['theta_prior_mean'] = float(np.nanmean(basin_theta_prior))
            row['theta_prior_std'] = float(np.nanstd(basin_theta_prior))
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values('expected_lag_mean')
    gamma_summary_path = os.path.join(save_dir, 'gamma_params_summary_by_basin.csv')
    summary_df.to_csv(gamma_summary_path, index=False)
    print(f"\n✓ Gamma basin summary saved to {gamma_summary_path}")
    print("\nScaled-gamma per-basin summary:")
    for _, row in summary_df.iterrows():
        print(
            f"  Segment {row['segment_id']}: alpha={row['alpha_mean']:.4f}, "
            f"theta={row['theta_mean']:.4f}, E[lag]={row['expected_lag_mean']:.4f}, "
            f"peak_lag={int(row['peak_lag_day'])}"
        )


def save_gamma_params_per_channel_csv(alpha, theta, lag_weights, channel_names, dates, segment_ids,
                                      seq_length, time_length, save_dir,
                                      alpha_prior=None, theta_prior=None):
    """
    Save per-channel scaled-gamma diagnostics.
    Args:
        alpha: [num_samples, seq, ch]
        theta: [num_samples, seq, ch]
        lag_weights: [num_samples, seq, ch, lag_len]
        channel_names: list[str] length=ch
    """
    segment_ids_norm = [_normalize_basin_id(seg) for seg in segment_ids]
    num_basins = len(segment_ids_norm)
    num_samples, seq_len, num_channels = alpha.shape
    lag_len = lag_weights.shape[-1]
    if time_length is None:
        time_length = len(dates)
    if channel_names is None:
        channel_names = [f"channel_{i}" for i in range(num_channels)]
    if len(channel_names) != num_channels:
        raise ValueError(
            f"channel_names length {len(channel_names)} does not match channels {num_channels}."
        )

    alpha_np = alpha.detach().cpu().numpy()
    theta_np = theta.detach().cpu().numpy()
    lag_weights_np = lag_weights.detach().cpu().numpy()
    alpha_prior_np = None if alpha_prior is None else alpha_prior.detach().cpu().numpy()
    theta_prior_np = None if theta_prior is None else theta_prior.detach().cpu().numpy()
    lag_axis = np.arange(lag_len, dtype=np.float32)
    expected_lag_np = (lag_weights_np * lag_axis[None, None, None, :]).sum(axis=-1)
    peak_lag_np = np.argmax(lag_weights_np, axis=-1)

    rows = []
    for sample_idx in range(num_samples):
        time_chunk_idx = sample_idx // num_basins
        basin_idx = sample_idx % num_basins
        start_idx = time_chunk_idx * seq_length
        for t in range(seq_len):
            date_idx = start_idx + t
            if date_idx >= time_length:
                continue
            for c in range(num_channels):
                row = {
                    "segment_id": segment_ids_norm[basin_idx],
                    "date": str(dates[date_idx]),
                    "channel_idx": int(c),
                    "channel_name": str(channel_names[c]),
                    "alpha": float(alpha_np[sample_idx, t, c]),
                    "theta": float(theta_np[sample_idx, t, c]),
                    "expected_lag": float(expected_lag_np[sample_idx, t, c]),
                    "peak_lag_day": int(peak_lag_np[sample_idx, t, c]),
                }
                if alpha_prior_np is not None:
                    row["alpha_prior"] = float(alpha_prior_np[sample_idx, t, c])
                if theta_prior_np is not None:
                    row["theta_prior"] = float(theta_prior_np[sample_idx, t, c])
                rows.append(row)

    ts_df = pd.DataFrame(rows)
    gamma_ts_path = os.path.join(save_dir, "gamma_params_per_channel_timeseries.csv")
    ts_df.to_csv(gamma_ts_path, index=False)
    print(f"\n✓ Gamma per-channel timeseries saved to {gamma_ts_path}")

    summary_rows = []
    for basin_idx in range(num_basins):
        basin_id = segment_ids_norm[basin_idx]
        basin_samples = slice(basin_idx, num_samples, num_basins)
        for c in range(num_channels):
            basin_alpha = alpha_np[basin_samples, :, c].reshape(-1)
            basin_theta = theta_np[basin_samples, :, c].reshape(-1)
            basin_expected_lag = expected_lag_np[basin_samples, :, c].reshape(-1)
            basin_weights = lag_weights_np[basin_samples, :, c, :].reshape(-1, lag_len)
            mean_curve = basin_weights.mean(axis=0)
            row = {
                "segment_id": basin_id,
                "channel_idx": int(c),
                "channel_name": str(channel_names[c]),
                "alpha_mean": float(np.mean(basin_alpha)),
                "alpha_std": float(np.std(basin_alpha)),
                "theta_mean": float(np.mean(basin_theta)),
                "theta_std": float(np.std(basin_theta)),
                "expected_lag_mean": float(np.mean(basin_expected_lag)),
                "expected_lag_std": float(np.std(basin_expected_lag)),
                "peak_lag_day": int(np.argmax(mean_curve)),
                "peak_weight": float(np.max(mean_curve)),
            }
            if alpha_prior_np is not None:
                basin_alpha_prior = alpha_prior_np[basin_samples, :, c].reshape(-1)
                row["alpha_prior_mean"] = float(np.nanmean(basin_alpha_prior))
                row["alpha_prior_std"] = float(np.nanstd(basin_alpha_prior))
            if theta_prior_np is not None:
                basin_theta_prior = theta_prior_np[basin_samples, :, c].reshape(-1)
                row["theta_prior_mean"] = float(np.nanmean(basin_theta_prior))
                row["theta_prior_std"] = float(np.nanstd(basin_theta_prior))
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["channel_idx", "expected_lag_mean", "segment_id"]
    )
    gamma_summary_path = os.path.join(save_dir, "gamma_params_per_channel_summary.csv")
    summary_df.to_csv(gamma_summary_path, index=False)
    print(f"\n✓ Gamma per-channel summary saved to {gamma_summary_path}")
