"""
Multi-modal entry point for basin-level salinity training.
__pycache__
For the basin-only baseline (SalinityLSTM), use `train_basin_baseline.py` instead.
Shared training/eval/IO infrastructure lives in `train_basin_utils.py`.
"""

import argparse
import os
import sys
import torch
from datetime import datetime

from data_basin import get_basin_dataloaders
from model_basin import (
    BasinMultiModalLSTM_BasinQuery,
    BasinMultiModalUNet_BasinQuery,
)

from train_basin_utils import (
    Tee,
    set_seed,
    _configure_data_paths,
    _apply_tiny_catchment_filter,
    save_run_metadata,
    _run_scaled_gamma_visualization_notebooks,
    _unpack_batch,
    train_model,
    test_model,
    device,
)


def _resolve_feature_indices(dataset, include_patterns, exclude_patterns, num_features, role, option_name):
    """Resolve feature-pattern args to basin-feature column indices.

    Returns None when no include patterns are given (the branch uses all features).
    Matching is by substring against the feature column names; a column is kept if
    it contains any include pattern and no exclude pattern.
    """
    if not include_patterns:
        return None
    names = list(getattr(dataset, "feature_names", []) or [])
    if not names:
        raise ValueError(
            f"{option_name} requires named feature columns, but none are available "
            "(basin_data_format='npz' does not carry feature names; use 'csv')."
        )
    if len(names) != num_features:
        raise ValueError(
            f"feature_names length {len(names)} != basin_input_size {num_features}."
        )
    includes = [p.strip() for p in include_patterns.split(",") if p.strip()]
    excludes = [p.strip() for p in (exclude_patterns or "").split(",") if p.strip()]
    indices = [
        i for i, name in enumerate(names)
        if any(p in name for p in includes) and not any(e in name for e in excludes)
    ]
    if not indices:
        raise ValueError(
            f"No basin feature columns matched {role} patterns {includes} (excludes {excludes})."
        )
    matched = [names[i] for i in indices]
    print(f"[INFO] {role} feature columns ({len(matched)}): {matched}")
    return indices


def _resolve_pattern_demand_supervision_proxy_channels(conus404_vars, proxy_mode, weight):
    if float(weight or 0.0) <= 0:
        return []
    mode = str(proxy_mode or "auto").lower()
    runoff_names = [name for name in ("ACRUNSF", "ACRUNSB") if name in conus404_vars]
    precip_names = [name for name in ("PREC_ACC_NC",) if name in conus404_vars]
    if mode == "auto":
        selected = runoff_names if runoff_names else precip_names
    elif mode == "runoff":
        selected = runoff_names
    elif mode == "precip":
        selected = precip_names
    else:
        raise ValueError("--pattern_demand_supervision_proxy must be one of: auto, runoff, precip.")
    if not selected:
        raise ValueError(
            f"Pattern demand supervision proxy '{mode}' requested but no matching CONUS404 "
            f"channel is present. Got conus404_vars={conus404_vars}."
        )
    indices = [conus404_vars.index(name) for name in selected]
    print(
        f"[INFO] Pattern demand supervision proxy: {mode} -> "
        f"{list(zip(selected, indices))}"
    )
    return indices


def _resolve_pattern_demand_context_channels(conus404_vars, proxy_mode):
    mode = str(proxy_mode or "none").lower()
    if mode == "none":
        print("[INFO] Pattern demand hydro context: disabled")
        return []
    runoff_names = [name for name in ("ACRUNSF", "ACRUNSB") if name in conus404_vars]
    precip_names = [name for name in ("PREC_ACC_NC",) if name in conus404_vars]
    if mode == "auto":
        selected = runoff_names if runoff_names else precip_names
    elif mode == "runoff":
        selected = runoff_names
    elif mode == "precip":
        selected = precip_names
    else:
        raise ValueError("--pattern_demand_context_proxy must be one of: none, auto, runoff, precip.")
    if not selected:
        raise ValueError(
            f"Pattern demand context proxy '{mode}' requested but no matching CONUS404 "
            f"channel is present. Got conus404_vars={conus404_vars}."
        )
    indices = [conus404_vars.index(name) for name in selected]
    print(
        f"[INFO] Pattern demand hydro context: {mode} -> "
        f"{list(zip(selected, indices))} (basin-mean current + delta)"
    )
    return indices


def _resolve_proxy_normalization(dataset, channel_indices):
    """Return train-derived raw-unit reconstruction stats for selected channels."""
    means = getattr(dataset, "conus404_train_mean", None)
    stds = getattr(dataset, "conus404_train_std", None)
    if means is None or stds is None:
        raise ValueError("CONUS404 normalization statistics are unavailable.")
    return (
        [float(means[index]) for index in channel_indices],
        [float(stds[index]) for index in channel_indices],
    )


def main():
    parser = argparse.ArgumentParser()

    # Training mode (direct only)
    parser.add_argument('--target', type=str, default='obs',
                        help='target variable: obs (observations) or sim (simulations)')

    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--grid_hidden_size', type=int, default=128)
    parser.add_argument('--spatial_encoder', type=str, default='cnn',
                        choices=['cnn', 'unet'],
                        help='spatial encoder backbone: cnn (default) or unet')
    parser.add_argument('--unet_base_channels', type=int, default=32,
                        help='base channel count for U-Net when spatial_encoder=unet')
    parser.add_argument('--basin_lstm_layers', type=int, default=1,
                        help='number of LSTM layers in BasinMultiModalLSTM_BasinQuery')
    parser.add_argument('--temporal_model', type=str, default='lstm',
                        choices=['lstm', 'mlp'],
                        help='temporal head for multi-modal models: lstm (default) or mlp (no recurrent state). '
                             'When conus_history_mechanism=scaled-gamma, this is forced to mlp.')
    parser.add_argument('--dropout', type=float, default=0.0)

    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader workers. >0 enables parallel mmap reads '
                             'that overlap with GPU compute. Try 4-8 on all-basin runs.')
    parser.add_argument('--no_gamma_per_cell', action='store_true',
                        help='Skip writing gamma_per_cell.npz / gamma_per_cell_daily.npz '
                             'during testing. Use on all-basin runs to avoid the ~tens-of-GB '
                             'in-RAM accumulation of per-cell gamma tensors. '
                             'Per-channel gamma exports still get written.')
    parser.add_argument('--no_save_attention', action='store_true',
                        help='Skip writing conus_attention.npz during testing. Use on all-basin '
                             'runs: the per-sample attention (+ no-bias attention + bias field) '
                             'over all cells/days is very large at full-collection scale.')
    parser.add_argument('--seq_length', type=int, default=180)
    parser.add_argument('--conus_history_mechanism', type=str, default='direct',
                        choices=['direct', 'scaled-gamma'],
                        help='CONUS temporal mechanism: direct=today only, scaled-gamma=learned per-cell lag weighting')
    parser.add_argument('--lag_window', type=int, default=0,
                        help='history window size in days for CONUS mechanism (0 means today only)')
    parser.add_argument('--scaled_gamma_hidden_dim', type=int, default=64,
                        help='hidden dimension for scaled-gamma parameter predictor')
    parser.add_argument('--scaled_gamma_pre_nn_hidden_dim', type=int, default=0,
                        help='hidden dimension for optional pre-NN before per-channel gamma (0 disables pre-NN)')
    parser.add_argument('--scaled_gamma_dem_prior_mode', type=str, default='none',
                        choices=['none', 'flowpath'],
                        help='optional DEM prior for scaled-gamma params: flowpath uses DEM band-2.')

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip_max_norm', type=float, default=1.0)
    parser.add_argument('--lr_schedule', type=str, choices=['none', 'step', 'cosine'], default='none',
                        help='learning-rate schedule; default keeps the original constant LR')
    parser.add_argument('--lr_step_epoch', type=int, default=25,
                        help='epoch interval for --lr_schedule step')
    parser.add_argument('--lr_step_gamma', type=float, default=0.2,
                        help='multiplicative LR drop for --lr_schedule step')
    parser.add_argument('--lr_min_factor', type=float, default=0.1,
                        help='minimum LR as a fraction of initial LR for --lr_schedule cosine')
    parser.add_argument('--train_fraction', type=float, default=1.0,
                        help='fraction of training time chunks to keep for sparsity tests; '
                             'validation/test split is unchanged')
    parser.add_argument('--train_subset_seed', type=int, default=21,
                        help='seed used to choose training chunks when train_fraction < 1')

    parser.add_argument('--basin_ids', type=str, nargs='+', default=None)
    parser.add_argument('--exclude_tiny_catchments', action='store_true',
                        help='exclude predefined tiny catchments (<5 valid cells)')
    parser.add_argument(
        '--basin_collection',
        type=str,
        choices=['16basins', '37basins', '50basins', 'allbasins', 'nitrate26'],
        default='allbasins',
        help='select dataset collection under data/<collection>/... for train/eval',
    )
    parser.add_argument(
        '--basin_data_format',
        type=str,
        choices=['npz', 'csv'],
        default='npz',
        help='tabular basin data backend: npz (legacy) or csv (per-basin files)',
    )

    parser.add_argument('--basin_data_file', type=str, default=None,
                        help='optional override for basin NPZ file (default from basin_collection)')
    parser.add_argument('--basin_data_dir', type=str, default=None,
                        help='directory of per-basin CSV files (default from basin_collection)')
    parser.add_argument('--basin_set_name', type=str, default=None,
                        help='named basin ID set file (<name>.txt under basin_set_dir)')
    parser.add_argument('--basin_set_dir', type=str, default=None,
                        help='directory containing basin set files')
    parser.add_argument('--use_upstream_sim', action='store_true',
                        help='use upstream-simulation NPZ from selected basin_collection')
    parser.add_argument('--conus404_dir', type=str, default=None,
                        help='Directory of per-basin CONUS404 .nc files (default from basin_collection)')
    parser.add_argument('--mask_dir', type=str, default=None,
                        help='Optional directory containing per-basin mask .npy files')
    parser.add_argument('--include_latlon', action='store_true',
                        help='append lat/lon as extra CONUS channels (requires per-basin .nc files)')
    parser.add_argument(
        '--conus404_vars',
        type=str,
        default='T2,PREC_ACC_NC,SNOW_ACC_NC',
        help='comma-separated CONUS404 variable names to load (order defines channel order)',
    )
    parser.add_argument(
        '--use_rain_minus_snow',
        action='store_true',
        help='replace the PREC_ACC_NC channel with rain (= PREC_ACC_NC - SNOW_ACC_NC) '
             'so the precipitation and snow input channels are disjoint by construction. '
             'Requires both PREC_ACC_NC and SNOW_ACC_NC in --conus404_vars.',
    )
    parser.add_argument('--dem_dir', type=str, default=None,
                        help='DEM directory (optional). If --use_dem is set and omitted, defaults to data/<basin_collection>/individual_basins_dem_4km')
    parser.add_argument('--dem_mask_dir', type=str, default=None)
    parser.add_argument('--use_dem', action='store_true',
                        help='enable DEM input (for scaled-gamma prior; default DEM dir is 4km)')
    parser.add_argument('--use_nlcd', action='store_true',
                        help='append annual NLCD as extra CONUS channel (4km only)')
    parser.add_argument('--enable_hydro_connectivity_bias', action='store_true',
                        help='add a learnable, tanh-bounded residual hydrologic connectivity bias '
                        'to the grid->basin attention logits, computed from soil moisture, '
                             'optional elevation/flow-path context, and the NLCD embedding (the '
                             'hydro_connectivity type requires --use_dem with >=2 DEM bands; uses '
                             'NLCD when --use_nlcd is set)')
    parser.add_argument(
        '--attention_bias_type',
        type=str,
        choices=['hydro_connectivity', 'pattern'],
        default='hydro_connectivity',
        help='attention-logit bias mechanism used when --enable_hydro_connectivity_bias is set. '
             'hydro_connectivity is the existing scalar per-cell bias. pattern uses a '
             'three-pattern dilution/enrichment/chemostasis demand-supply compatibility bias.',
    )
    parser.add_argument('--hydro_conn_hidden_dim', type=int, default=32,
                        help='hidden width of the attention bias MLP')
    parser.add_argument('--pattern_demand_temperature', type=float, default=1.0,
                        help='softmax temperature for the pattern-bias demand distribution; '
                             'values >1 soften dilution/enrichment/chemostasis demand')
    parser.add_argument('--pattern_attention_mix_alpha', type=float, default=0.0,
                        help='fixed fraction of spatial context from pattern-only attention. '
                             'Values in (0, 1] enable attention mixing; 0 keeps the legacy '
                             'additive-logit pattern bias.')
    parser.add_argument('--pattern_demand_supervision_weight', type=float, default=0.0,
                        help='auxiliary CE loss weight for pattern demand. Labels are generated '
                             'from salinity-vs-hydro-proxy response; 0 disables the auxiliary loss.')
    parser.add_argument('--pattern_demand_supervision_proxy', type=str, default='auto',
                        choices=['auto', 'runoff', 'precip'],
                        help='hydro proxy for pattern demand supervision. auto prefers '
                             'ACRUNSF+ACRUNSB runoff and falls back to PREC_ACC_NC.')
    parser.add_argument('--pattern_demand_supervision_slope_threshold', type=float, default=0.1,
                        help='absolute rolling log(C)-log(Q) slope boundary. Slopes below the '
                             'negative boundary are dilution, above the positive boundary are '
                             'enrichment, and slopes inside the boundary are chemostasis.')
    parser.add_argument('--pattern_demand_supervision_slope_window', type=int, default=30,
                        help='trailing window length in days for the log(C)-log(Q) regression.')
    parser.add_argument('--pattern_demand_supervision_min_observations', type=int, default=5,
                        help='minimum positive paired salinity/proxy observations in a slope window.')
    parser.add_argument('--pattern_demand_supervision_min_log_proxy_std', type=float, default=0.1,
                        help='minimum standard deviation of log raw proxy within a slope window.')
    parser.add_argument('--pattern_demand_context_proxy', type=str, default='none',
                        choices=['none', 'auto', 'runoff', 'precip'],
                        help='optional hydro proxy appended to the pattern-demand branch as '
                             'basin-mean current value and one-day delta. auto prefers '
                             'ACRUNSF+ACRUNSB runoff and falls back to PREC_ACC_NC.')
    parser.add_argument('--query_feature_patterns', type=str, default=None,
                        help='comma-separated substrings selecting which basin (tabular) feature '
                             'columns feed the spatial-attention query. A column is used if it '
                             'contains any pattern. Default (None) uses ALL features for the query. '
                             'The prediction head always sees the full feature vector. '
                             'Example: "pr_,tmmn_0,tmmx_0,mean_natl_baseflow,upstream_sim"')
    parser.add_argument('--query_feature_exclude_patterns', type=str, default=None,
                        help='comma-separated substrings to EXCLUDE from the query selection '
                             '(applied after --query_feature_patterns). Useful to drop near-static '
                             'long-lag climatology, e.g. "180days_mean,1years_mean,5years_mean".')
    parser.add_argument('--pattern_demand_feature_patterns', type=str, default=None,
                        help='comma-separated substrings selecting basin feature columns for the '
                             'pattern-bias demand branch. Default (None) uses ALL basin features, '
                             'independent of --query_feature_patterns.')
    parser.add_argument('--pattern_demand_feature_exclude_patterns', type=str, default=None,
                        help='comma-separated substrings to EXCLUDE from the pattern-demand feature '
                             'selection. Ignored when --pattern_demand_feature_patterns is unset.')
    parser.add_argument('--soil_moisture_var', type=str, default='SMOIS_0_2M',
                        help='CONUS404 soil-moisture variable name fed to the hydrologic '
                             'connectivity bias (must be present in --conus404_vars when '
                             '--enable_hydro_connectivity_bias is set)')
    parser.add_argument('--nlcd_dir', type=str, default=None,
                        help='Directory containing per-basin onehot_YYYY.npz files (default from basin_collection)')
    parser.add_argument(
        '--disable_auto_gamma_notebooks',
        action='store_true',
        help='disable automatic execution of gamma visualization notebooks after scaled-gamma test run',
    )
    parser.add_argument('--exclude_basins', type=str, nargs='*', default=['152_1', '2136_1', '240_1', '272_1', '278_1', '63_1', '208_1'],
                        help='basin IDs to exclude from the secondary evaluation')
    parser.add_argument('--resume_model', type=str, default=None,
                        help='path to a trained model to load (direct mode only)')
    parser.add_argument('--eval_only', action='store_true',
                        help='skip training and only run evaluation (direct mode only)')

    parser.add_argument('--run_id', type=str, default='')
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--results_root', type=str,
                        default='ALL_Results/Test_{collection}_scaled_gamma_newmodeltype',
                        help='root directory for run outputs. {collection} is replaced by '
                             '--basin_collection at runtime.')

    args = parser.parse_args()
    args.conus404_vars = [v.strip() for v in args.conus404_vars.split(',') if v.strip()]
    if not args.conus404_vars:
        raise ValueError("conus404_vars must include at least one variable name.")
    if args.lag_window < 0:
        raise ValueError("lag_window must be >= 0.")
    if args.unet_base_channels <= 0:
        raise ValueError("unet_base_channels must be > 0.")
    if args.lr_step_epoch <= 0:
        raise ValueError("--lr_step_epoch must be > 0.")
    if not (0 < args.lr_step_gamma <= 1):
        raise ValueError("--lr_step_gamma must be in (0, 1].")
    if not (0 <= args.lr_min_factor <= 1):
        raise ValueError("--lr_min_factor must be in [0, 1].")
    if args.pattern_demand_temperature <= 0:
        raise ValueError("--pattern_demand_temperature must be > 0.")
    if not 0 <= args.pattern_attention_mix_alpha <= 1:
        raise ValueError("--pattern_attention_mix_alpha must be in [0, 1].")
    if args.pattern_attention_mix_alpha > 0 and (
        not args.enable_hydro_connectivity_bias or args.attention_bias_type != "pattern"
    ):
        raise ValueError(
            "--pattern_attention_mix_alpha > 0 requires --enable_hydro_connectivity_bias "
            "and --attention_bias_type pattern."
        )
    if args.pattern_demand_supervision_weight < 0:
        raise ValueError("--pattern_demand_supervision_weight must be >= 0.")
    if args.pattern_demand_supervision_slope_threshold < 0:
        raise ValueError("--pattern_demand_supervision_slope_threshold must be >= 0.")
    if args.pattern_demand_supervision_slope_window < 2:
        raise ValueError("--pattern_demand_supervision_slope_window must be >= 2.")
    if not 2 <= args.pattern_demand_supervision_min_observations <= args.pattern_demand_supervision_slope_window:
        raise ValueError(
            "--pattern_demand_supervision_min_observations must be between 2 and the slope window."
        )
    if args.pattern_demand_supervision_min_log_proxy_std <= 0:
        raise ValueError("--pattern_demand_supervision_min_log_proxy_std must be > 0.")
    if (
        args.enable_hydro_connectivity_bias
        and args.attention_bias_type == "hydro_connectivity"
        and not args.use_dem
    ):
        raise ValueError("hydro_connectivity attention bias requires --use_dem.")
    if args.enable_hydro_connectivity_bias and args.soil_moisture_var not in args.conus404_vars:
        raise ValueError(
            f"--enable_hydro_connectivity_bias requires the soil-moisture variable "
            f"'{args.soil_moisture_var}' in --conus404_vars. Got: {args.conus404_vars}"
        )
    if args.conus_history_mechanism == "scaled-gamma" and args.temporal_model != "mlp":
        print(
            f"[INFO] conus_history_mechanism=scaled-gamma requires temporal_model=mlp; "
            f"overriding temporal_model {args.temporal_model} -> mlp"
        )
        args.temporal_model = "mlp"


    path_cfg = _configure_data_paths(args)
    conus_4km_dir = path_cfg["conus404_dir"]
    dem_4km_dir = path_cfg["dem_4km_dir"]

    if args.use_dem:
        if args.dem_dir is None:
            args.dem_dir = dem_4km_dir
    else:
        args.dem_dir = None
        args.dem_mask_dir = None

    if args.use_nlcd:
        if args.nlcd_dir is None:
            args.nlcd_dir = path_cfg["nlcd_dir"]
    else:
        args.nlcd_dir = None

    dem_prior_active = (
        args.conus_history_mechanism == "scaled-gamma"
        and args.lag_window > 0
        and args.scaled_gamma_dem_prior_mode != "none"
    )
    if args.scaled_gamma_dem_prior_mode != "none" and not args.use_dem:
        raise ValueError("scaled_gamma_dem_prior_mode requires --use_dem.")
    if args.scaled_gamma_dem_prior_mode != "none" and not dem_prior_active:
        raise ValueError(
            "scaled_gamma_dem_prior_mode requires --conus_history_mechanism scaled-gamma "
            "and --lag_window > 0."
        )
    dem_consumed_by_bias = args.enable_hydro_connectivity_bias
    if args.use_dem and not dem_prior_active and not dem_consumed_by_bias:
        raise ValueError(
            "--use_dem is only consumed by scaled-gamma DEM prior modes or by "
            "--enable_hydro_connectivity_bias in train_basin.py. "
            "Use --scaled_gamma_dem_prior_mode flowpath with --lag_window > 0, "
            "or enable the hydrologic connectivity bias."
        )

    if args.basin_data_format == "npz":
        if not os.path.isfile(args.basin_data_file):
            raise ValueError(f"basin_data_file does not exist: {args.basin_data_file}")
    else:
        if not os.path.isdir(args.basin_data_dir):
            raise ValueError(f"basin_data_dir must be a directory: {args.basin_data_dir}")
    # NLCD must align with the 4km CONUS grid. Accept both the configured 4km CONUS
    # dir and its streaming "_npy" sibling (the current data layout).
    conus_4km_variants = {os.path.normpath(conus_4km_dir), os.path.normpath(conus_4km_dir + "_npy")}
    if args.use_nlcd and os.path.normpath(args.conus404_dir) not in conus_4km_variants:
        raise ValueError(
            f"use_nlcd is only supported with the 4km CONUS dir "
            f"({conus_4km_dir} or {conus_4km_dir}_npy). Got: {args.conus404_dir}"
        )
    if not os.path.isdir(args.conus404_dir):
        raise ValueError(f"conus404_dir must be a directory: {args.conus404_dir}")
    if args.use_nlcd and not os.path.isdir(args.nlcd_dir):
        raise ValueError(f"nlcd_dir must be a directory when use_nlcd is enabled: {args.nlcd_dir}")
    if args.use_dem and args.dem_dir is not None and not os.path.isdir(args.dem_dir):
        raise ValueError(f"dem_dir must be a directory when use_dem is enabled: {args.dem_dir}")

    args.run_time_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.use_dem:
        if args.dem_dir == dem_4km_dir:
            dem_tag = "dem_4km"
        elif args.dem_dir is not None and "1km" in os.path.basename(args.dem_dir.rstrip("/")):
            dem_tag = "dem_1km"
        else:
            dem_tag = "dem_custom"
    else:
        dem_tag = "no_dem"
    model_tag = (
        "multi_modal_unet_basin_query"
        if args.spatial_encoder == "unet"
        else "multi_modal_basin_query"
    )
    if args.scaled_gamma_dem_prior_mode == "flowpath":
        nlcd_tag = "nlcd" if args.use_nlcd else "no_nlcd"
        run_tag = f'{model_tag}_{dem_tag}_{nlcd_tag}_flow'
    else:
        nlcd_tag = "nlcd" if args.use_nlcd else "no_nlcd"
        run_tag = f'{model_tag}_{dem_tag}_{nlcd_tag}'
    results_root = args.results_root.format(collection=args.basin_collection)
    log_dir = os.path.join(
        results_root,
        run_tag,
        f'run_{args.run_id}_{args.run_time_id}',
    )
    os.makedirs(log_dir, exist_ok=True)

    console_log_path = os.path.join(log_dir, "console_output.txt")
    sys.stdout = Tee(console_log_path)
    print(f"[INFO] basin_collection: {args.basin_collection}")
    print(f"[INFO] basin_data_format: {args.basin_data_format}")
    if args.basin_data_format == "npz":
        print(f"[INFO] basin_data_file: {args.basin_data_file}")
    else:
        print(f"[INFO] basin_data_dir: {args.basin_data_dir}")
    if args.basin_set_name:
        print(f"[INFO] basin_set_name: {args.basin_set_name}")
    print(f"[INFO] conus404_dir: {args.conus404_dir}")
    print(f"[INFO] conus404_vars: {args.conus404_vars}")
    print(f"[INFO] learning rate: {args.learning_rate}")
    if args.use_dem:
        print(f"[INFO] dem_dir: {args.dem_dir}")
    if args.use_nlcd:
        print(f"[INFO] nlcd_dir: {args.nlcd_dir}")
    args.basin_ids = _apply_tiny_catchment_filter(args)
    save_run_metadata(args, log_dir, run_type="train_basin")

    # Log hyperparameters to train.log
    log_path = os.path.join(log_dir, "train.log")
    with open(log_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("TRAINING CONFIGURATION\n")
        f.write("="*70 + "\n")
        f.write(f"Run ID: {args.run_id}_{args.run_time_id}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Device: {device}\n")
        f.write("\n")
        f.write("Hyperparameters:\n")
        f.write("-"*70 + "\n")
        for arg, value in vars(args).items():
            f.write(f"  {arg}: {value}\n")
        f.write("="*70 + "\n")

    set_seed(args.seed)

    # When scaled-gamma is enabled, prepend lag_window CONUS days as warmup so
    # every basin day has L real lookback days (no day-0 padding).
    gamma_lag_window = 0
    if args.conus_history_mechanism == "scaled-gamma" and args.lag_window > 0:
        gamma_lag_window = args.lag_window
        print(f"[INFO] Scaled-gamma warmup: prepending {gamma_lag_window} CONUS days per chunk; "
              f"first {gamma_lag_window} basin days are dropped from each split.")

    dl_train, dl_valid = get_basin_dataloaders(
        basin_data_file=args.basin_data_file,
        conus404_dir=args.conus404_dir,
        basin_data_format=args.basin_data_format,
        basin_data_dir=args.basin_data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        target=args.target,
        seq_length=args.seq_length,
        basin_ids=args.basin_ids,
        include_latlon=args.include_latlon,
        conus404_vars=args.conus404_vars,
        use_rain_minus_snow=args.use_rain_minus_snow,
        mask_dir=args.mask_dir,
        dem_dir=args.dem_dir,
        dem_mask_dir=args.dem_mask_dir,
        use_nlcd=args.use_nlcd,
        nlcd_dir=args.nlcd_dir,
        skip_spatial=False,
        gamma_lag_window=gamma_lag_window,
        train_fraction=args.train_fraction,
        train_subset_seed=args.train_subset_seed,
    )
    sample_basin, sample_spatial, sample_mask, _, _, _, sample_dem, _ = _unpack_batch(next(iter(dl_train)))
    basin_input_size = sample_basin.shape[-1]

    # Resolve which basin features feed the attention query (None = use all).
    query_feature_indices = _resolve_feature_indices(
        dl_train.dataset,
        include_patterns=args.query_feature_patterns,
        exclude_patterns=args.query_feature_exclude_patterns,
        num_features=basin_input_size,
        role="query",
        option_name="--query_feature_patterns",
    )
    pattern_demand_feature_indices = _resolve_feature_indices(
        dl_train.dataset,
        include_patterns=args.pattern_demand_feature_patterns,
        exclude_patterns=args.pattern_demand_feature_exclude_patterns,
        num_features=basin_input_size,
        role="pattern demand",
        option_name="--pattern_demand_feature_patterns",
    )

    print("Data dimensions:")
    print(f"  Basin input size: {basin_input_size}")
    if query_feature_indices is not None:
        print(f"  Query features: {len(query_feature_indices)} of {basin_input_size} "
              f"(head still uses all {basin_input_size})")
    else:
        print(f"  Query features: all {basin_input_size}")
    if pattern_demand_feature_indices is not None:
        print(f"  Pattern demand features: {len(pattern_demand_feature_indices)} of {basin_input_size}")
    else:
        print(f"  Pattern demand features: all {basin_input_size}")
    pattern_demand_supervision_proxy_channel_indices = _resolve_pattern_demand_supervision_proxy_channels(
        args.conus404_vars,
        args.pattern_demand_supervision_proxy,
        args.pattern_demand_supervision_weight,
    )
    (
        pattern_demand_supervision_proxy_channel_means,
        pattern_demand_supervision_proxy_channel_stds,
    ) = _resolve_proxy_normalization(
        dl_train.dataset,
        pattern_demand_supervision_proxy_channel_indices,
    )
    pattern_demand_context_channel_indices = _resolve_pattern_demand_context_channels(
        args.conus404_vars,
        args.pattern_demand_context_proxy,
    )
    spatial_feature_dim = sample_spatial.shape[2]
    print(f"  Spatial tensor shape: {tuple(sample_spatial.shape)} (expected [batch, seq, channels, H, W])")
    print(f"  Spatial channels: {spatial_feature_dim}")
    print(f"  CONUS404 mask shape: {tuple(sample_mask.shape)}")
    print(f"  CONUS history mechanism: {args.conus_history_mechanism}")
    print(f"  Lag window: {args.lag_window}")
    print(f"  Scaled-gamma hidden dim: {args.scaled_gamma_hidden_dim}")
    print(f"  Scaled-gamma pre-NN hidden dim: {args.scaled_gamma_pre_nn_hidden_dim}")
    print(f"  Scaled-gamma DEM prior mode: {args.scaled_gamma_dem_prior_mode}")
    print(f"  Temporal model: {args.temporal_model}")
    print(f"  Spatial encoder: {args.spatial_encoder}")
    if args.spatial_encoder == "unet":
        print(f"  U-Net base channels: {args.unet_base_channels}")
    if args.use_dem and args.dem_dir == dem_4km_dir:
        print("  DEM: enabled (4km)")
    elif args.use_dem:
        print("  DEM: enabled (custom)")
    else:
        print("  DEM: disabled")
    if args.use_nlcd:
        print("  NLCD: enabled")
    else:
        print("  NLCD: disabled")
    if args.enable_hydro_connectivity_bias:
        print(f"  Attention bias: enabled ({args.attention_bias_type}, hidden_dim={args.hydro_conn_hidden_dim})")
        if args.attention_bias_type == "pattern":
            supply_inputs = ["soil moisture"]
            if args.use_dem:
                supply_inputs.extend(["elevation", "flow-path distance"])
            if args.use_nlcd:
                supply_inputs.append("NLCD")
            print(f"  Pattern supply inputs: {', '.join(supply_inputs)}")
            print(f"  Pattern demand temperature: {args.pattern_demand_temperature}")
            if args.pattern_attention_mix_alpha > 0:
                print(f"  Pattern attention mixture alpha: {args.pattern_attention_mix_alpha}")
            else:
                print("  Pattern attention mixture: disabled (legacy additive logits)")
            if pattern_demand_context_channel_indices:
                print(
                    "  Pattern demand hydro context: "
                    f"{args.pattern_demand_context_proxy} channels={pattern_demand_context_channel_indices} "
                    "(basin-mean current + delta)"
                )
            if args.pattern_demand_supervision_weight > 0:
                print(f"  Pattern demand supervision weight: {args.pattern_demand_supervision_weight}")
    else:
        print("  Attention bias: disabled")

    print("  Spatial attention query: basin features (today)")
    dem_feature_dim = 0
    if args.use_dem:
        if sample_dem is None:
            raise ValueError("use_dem is enabled but sample DEM batch is missing.")
        dem_feature_dim = int(sample_dem.shape[1])
    conus_feature_dim = None
    if dem_feature_dim > 0:
        conus_feature_dim = spatial_feature_dim
    nlcd_feature_dim = 0
    if args.use_nlcd:
        nlcd_feature_dim = int(dl_train.dataset.nlcd_year_stack.shape[2])
        print(f"  NLCD channels: {nlcd_feature_dim}  (embedding feeds the connectivity bias only)")
    soil_moisture_channel_idx = None
    if args.enable_hydro_connectivity_bias:
        soil_moisture_channel_idx = args.conus404_vars.index(args.soil_moisture_var)
        print(f"  Soil-moisture channel for connectivity bias: '{args.soil_moisture_var}' "
              f"(index {soil_moisture_channel_idx})")
    common_kwargs = dict(
        basin_input_size=basin_input_size,
        grid_feature_dim=spatial_feature_dim,
        dem_feature_dim=dem_feature_dim,
        conus_feature_dim=conus_feature_dim,
        nlcd_feature_dim=nlcd_feature_dim,
        basin_hidden_size=args.hidden_size,
        grid_hidden_size=args.grid_hidden_size,
        lstm_layers=args.basin_lstm_layers,
        output_size=1,
        dropout=args.dropout,
        history_mechanism=args.conus_history_mechanism,
        lag_window=args.lag_window,
        scaled_gamma_hidden_dim=args.scaled_gamma_hidden_dim,
        scaled_gamma_pre_nn_hidden_dim=args.scaled_gamma_pre_nn_hidden_dim,
        scaled_gamma_dem_prior_mode=args.scaled_gamma_dem_prior_mode,
        temporal_model=args.temporal_model,
        enable_hydro_connectivity_bias=args.enable_hydro_connectivity_bias,
        attention_bias_type=args.attention_bias_type,
        hydro_conn_hidden_dim=args.hydro_conn_hidden_dim,
        pattern_demand_temperature=args.pattern_demand_temperature,
        pattern_attention_mix_alpha=args.pattern_attention_mix_alpha,
        soil_moisture_channel_idx=soil_moisture_channel_idx,
        query_feature_indices=query_feature_indices,
        pattern_demand_feature_indices=pattern_demand_feature_indices,
        pattern_demand_context_channel_indices=pattern_demand_context_channel_indices,
    )
    if args.spatial_encoder == "unet":
        model = BasinMultiModalUNet_BasinQuery(
            **common_kwargs,
            unet_base_channels=args.unet_base_channels,
        ).to(device)
    else:
        model = BasinMultiModalLSTM_BasinQuery(**common_kwargs).to(device)

    if args.resume_model:
        if not os.path.exists(args.resume_model):
            raise FileNotFoundError(f"Resume model not found: {args.resume_model}")
        print(f"✓ Loading model: {args.resume_model}")
        model.load_state_dict(torch.load(args.resume_model, map_location=device))

    if not args.eval_only:
        model = train_model(
            model=model,
            dl_train=dl_train,
            dl_valid=dl_valid,
            max_epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            grad_clip_max_norm=args.grad_clip_max_norm,
            save_dir=log_dir,
            log_attn_logits=True,
            log_attn_softmax=True,
            lr_schedule=args.lr_schedule,
            lr_step_epoch=args.lr_step_epoch,
            lr_step_gamma=args.lr_step_gamma,
            lr_min_factor=args.lr_min_factor,
            pattern_demand_supervision_weight=args.pattern_demand_supervision_weight,
            pattern_demand_supervision_proxy_channel_indices=pattern_demand_supervision_proxy_channel_indices,
            pattern_demand_supervision_proxy_channel_means=pattern_demand_supervision_proxy_channel_means,
            pattern_demand_supervision_proxy_channel_stds=pattern_demand_supervision_proxy_channel_stds,
            pattern_demand_supervision_slope_threshold=args.pattern_demand_supervision_slope_threshold,
            pattern_demand_supervision_slope_window=args.pattern_demand_supervision_slope_window,
            pattern_demand_supervision_min_observations=args.pattern_demand_supervision_min_observations,
            pattern_demand_supervision_min_log_proxy_std=args.pattern_demand_supervision_min_log_proxy_std,
        )
    else:
        print("Skipping training (eval-only mode).")

    test_model(
        model=model,
        dl_test=dl_valid,
        save_dir=log_dir,
        dates=dl_valid.dataset.dates,
        segment_ids=dl_valid.dataset.segment_ids,
        seq_length=args.seq_length,
        time_length=dl_valid.dataset.time_length,
        save_attention=not args.no_save_attention,
        exclude_basins=args.exclude_basins,
        skip_gamma_per_cell=args.no_gamma_per_cell,
        pattern_demand_supervision_proxy_channel_indices=pattern_demand_supervision_proxy_channel_indices,
        pattern_demand_supervision_proxy_channel_means=pattern_demand_supervision_proxy_channel_means,
        pattern_demand_supervision_proxy_channel_stds=pattern_demand_supervision_proxy_channel_stds,
        pattern_demand_supervision_slope_threshold=args.pattern_demand_supervision_slope_threshold,
        pattern_demand_supervision_slope_window=args.pattern_demand_supervision_slope_window,
        pattern_demand_supervision_min_observations=args.pattern_demand_supervision_min_observations,
        pattern_demand_supervision_min_log_proxy_std=args.pattern_demand_supervision_min_log_proxy_std,
    )
    if (
        args.conus_history_mechanism == "scaled-gamma"
        and not args.disable_auto_gamma_notebooks
    ):
        _run_scaled_gamma_visualization_notebooks(log_dir)

    sys.stdout.close()
    sys.stdout = sys.__stdout__
    print(f"\nConsole output saved to: {console_log_path}")


if __name__ == '__main__':
    main()
