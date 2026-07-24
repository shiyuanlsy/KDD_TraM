"""
Basin-level dataset for per-basin CONUS404 inputs + per-basin masks.

Expects each spatial modality directory to contain per-basin subfolders in the
post-conversion .npy layout (built by scripts/convert_gridded_to_npy.py):

    <conus404_dir>/basin{ID}/{conus.npy, mask.npy, meta.json}
    <dem_dir>    /basin{ID}/{dem.npy,   mask.npy, meta.json}
    <nlcd_dir>   /basin{ID}/{nlcd.npy,  mask.npy, meta.json}

All arrays are stored north-at-top. meta.json carries var/year/band names, the
CRS WKT, the affine transform, x/y centers, and pixel-centered lat/lon grids.
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from pathlib import Path
import pandas as pd


def _load_basin_meta(npy_dir, seg_id):
    """Read meta.json for one basin in a *_npy directory."""
    meta_path = Path(npy_dir) / f"basin{seg_id}" / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing basin meta.json: {meta_path}")
    return json.loads(meta_path.read_text())


def _normalize_segment_id(seg_id):
    if isinstance(seg_id, bytes):
        return seg_id.decode("utf-8")
    return str(seg_id)


_PER_BASIN_NPZ_KEYS = {
    "x_trn", "x_tst",
    "y_obs_trn", "y_obs_tst",
    "y_sim_trn", "y_sim_tst",
    "segment_ids",
}


def _load_basin_data_from_npz(basin_data_file, basin_ids=None):
    with np.load(basin_data_file, allow_pickle=True) as d:
        all_seg_ids = np.asarray(
            [_normalize_segment_id(s) for s in d["segment_ids"]],
            dtype=str,
        )
        if basin_ids is None:
            keep_indices = None
        else:
            requested = {_normalize_segment_id(s) for s in basin_ids}
            keep_indices = np.array(
                [i for i, sid in enumerate(all_seg_ids) if sid in requested],
                dtype=int,
            )
            if keep_indices.size == 0:
                raise ValueError(
                    f"None of basin_ids {sorted(requested)} found in {basin_data_file}. "
                    f"Available: {all_seg_ids.tolist()}"
                )
        out = {}
        for k in d.files:
            arr = d[k]
            if keep_indices is not None and k in _PER_BASIN_NPZ_KEYS:
                arr = arr[keep_indices]
            out[k] = arr
        return out


def _discover_basin_csv_files(basin_data_dir, basin_ids=None):
    basin_data_dir = Path(basin_data_dir)
    if not basin_data_dir.is_dir():
        raise ValueError(f"basin_data_dir must be a directory: {basin_data_dir}")
    csv_files = {}
    for csv_path in sorted(basin_data_dir.glob("*.csv")):
        stem = csv_path.stem
        if stem in {"basin_registry", "schema"}:
            continue
        seg_id = stem[5:] if stem.startswith("basin") else stem
        if not seg_id:
            continue
        if seg_id in csv_files:
            raise ValueError(
                f"Duplicate basin CSV for segment_id={seg_id}: "
                f"{csv_files[seg_id]} and {csv_path}"
            )
        csv_files[seg_id] = csv_path
    if not csv_files:
        raise ValueError(f"No basin CSV files found in {basin_data_dir}")
    if basin_ids is not None:
        requested = {_normalize_segment_id(s) for s in basin_ids}
        kept = {sid: p for sid, p in csv_files.items() if sid in requested}
        if not kept:
            raise ValueError(
                f"None of basin_ids {sorted(requested)} found in {basin_data_dir}. "
                f"Available: {sorted(csv_files.keys())}"
            )
        csv_files = kept
    return csv_files


def _load_basin_data_from_csv_dir(basin_data_dir, basin_ids=None):
    csv_files = _discover_basin_csv_files(basin_data_dir, basin_ids=basin_ids)
    ordered_seg_ids = sorted(csv_files.keys())

    x_trn_list = []
    x_tst_list = []
    y_obs_trn_list = []
    y_obs_tst_list = []
    y_sim_trn_list = []
    y_sim_tst_list = []
    train_dates_ref = None
    test_dates_ref = None
    feature_cols_ref = None

    required = {"date", "segment_id", "split", "y_obs", "y_sim"}
    for seg_id in ordered_seg_ids:
        csv_path = csv_files[seg_id]
        df = pd.read_csv(csv_path)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {csv_path}")

        feature_cols = [c for c in df.columns if c.startswith("feat_")]
        if not feature_cols:
            feature_cols = [c for c in df.columns if c not in required]
        if not feature_cols:
            raise ValueError(f"No feature columns found in {csv_path}")

        if feature_cols_ref is None:
            feature_cols_ref = feature_cols
        elif feature_cols != feature_cols_ref:
            raise ValueError(
                f"Feature columns mismatch for basin {seg_id}. "
                f"Expected {len(feature_cols_ref)} columns from first basin."
            )

        df = df.copy()
        df["split"] = df["split"].astype(str).str.lower()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")

        trn = df[df["split"] == "train"]
        tst = df[df["split"] == "test"]
        if trn.empty or tst.empty:
            raise ValueError(
                f"Basin {seg_id} in {csv_path} must contain both train and test rows."
            )

        train_dates = trn["date"].to_numpy(dtype="datetime64[ns]")
        test_dates = tst["date"].to_numpy(dtype="datetime64[ns]")
        if train_dates_ref is None:
            train_dates_ref = train_dates
            test_dates_ref = test_dates
        else:
            if train_dates.shape != train_dates_ref.shape or not np.array_equal(train_dates, train_dates_ref):
                raise ValueError(f"Train dates mismatch for basin {seg_id} in {csv_path}")
            if test_dates.shape != test_dates_ref.shape or not np.array_equal(test_dates, test_dates_ref):
                raise ValueError(f"Test dates mismatch for basin {seg_id} in {csv_path}")

        x_trn_list.append(trn[feature_cols_ref].to_numpy(dtype=np.float32))
        x_tst_list.append(tst[feature_cols_ref].to_numpy(dtype=np.float32))
        y_obs_trn_list.append(trn["y_obs"].to_numpy(dtype=np.float32))
        y_obs_tst_list.append(tst["y_obs"].to_numpy(dtype=np.float32))
        y_sim_trn_list.append(trn["y_sim"].to_numpy(dtype=np.float32))
        y_sim_tst_list.append(tst["y_sim"].to_numpy(dtype=np.float32))

    x_trn = np.stack(x_trn_list, axis=0)
    x_tst = np.stack(x_tst_list, axis=0)
    y_obs_trn = np.stack(y_obs_trn_list, axis=0)
    y_obs_tst = np.stack(y_obs_tst_list, axis=0)
    y_sim_trn = np.stack(y_sim_trn_list, axis=0)
    y_sim_tst = np.stack(y_sim_tst_list, axis=0)
    segment_ids = np.asarray(ordered_seg_ids, dtype=str)

    return {
        "x_trn": x_trn,
        "x_tst": x_tst,
        "y_obs_trn": y_obs_trn,
        "y_obs_tst": y_obs_tst,
        "y_sim_trn": y_sim_trn,
        "y_sim_tst": y_sim_tst,
        "segment_ids": segment_ids,
        "train_dates": train_dates_ref,
        "test_dates": test_dates_ref,
        "num_features": np.int64(len(feature_cols_ref)),
        "feature_names": list(feature_cols_ref),
    }


def _load_basin_data(basin_data_format, basin_data_file=None, basin_data_dir=None, basin_ids=None):
    fmt = str(basin_data_format).lower()
    if fmt == "npz":
        if basin_data_file is None:
            raise ValueError("basin_data_file is required when basin_data_format=npz.")
        return _load_basin_data_from_npz(basin_data_file, basin_ids=basin_ids)
    if fmt == "csv":
        if basin_data_dir is None:
            raise ValueError("basin_data_dir is required when basin_data_format=csv.")
        return _load_basin_data_from_csv_dir(basin_data_dir, basin_ids=basin_ids)
    raise ValueError(f"Unsupported basin_data_format: {basin_data_format}")


class BasinDataset(Dataset):
    """
    Each sample = one basin + one time chunk.

    Expected basin .npz keys:
        - x_trn/x_tst: (num_basins, time, num_features)
        - y_obs_trn/y_obs_tst and y_sim_trn/y_sim_tst
        - segment_ids, train_dates, test_dates

    Expected per-basin CSV columns (basin_data_format='csv'):
        - date, segment_id, split, y_obs, y_sim
        - feature columns (default prefix feat_*)

    Expected per-basin gridded layout (one subfolder per basin per modality):
        - <conus404_dir>/basin{ID}/{conus.npy, mask.npy, meta.json}
        - <dem_dir>    /basin{ID}/{dem.npy,   mask.npy, meta.json}
        - <nlcd_dir>   /basin{ID}/{nlcd.npy,  mask.npy, meta.json}
    All arrays are stored north-at-top. mask_dir / dem_mask_dir args are
    accepted for back-compat with existing call sites but are ignored: the
    mask now always lives next to its modality file.
    """
    def __init__(
        self,
        basin_data_file,
        conus404_dir,
        basin_data_format='npz',
        basin_data_dir=None,
        mask_dir=None,
        dem_dir=None,
        dem_mask_dir=None,
        use_nlcd=False,
        nlcd_dir=None,
        split='train',
        target='obs',
        seq_length=180,
        basin_ids=None,
        include_latlon=False,
        conus404_vars=None,
        use_rain_minus_snow=False,
        skip_spatial=False,
        gamma_lag_window=0,
    ):
        self.split = split
        self.target = target
        self.seq_length = seq_length
        self.use_dem = dem_dir is not None
        self.basin_ids = basin_ids
        self.dem_dir = dem_dir
        self.dem_mask_dir = dem_mask_dir
        self.use_nlcd = use_nlcd
        self.nlcd_dir = nlcd_dir
        self._debug_printed = False
        self.include_latlon = include_latlon
        self.gamma_lag_window = int(gamma_lag_window)
        if self.gamma_lag_window < 0:
            raise ValueError("gamma_lag_window must be >= 0.")
        if conus404_vars is None:
            conus404_vars = ["T2", "PREC_ACC_NC", "SNOW_ACC_NC"]
        self.conus404_vars = [str(v).strip() for v in conus404_vars if str(v).strip()]
        if not self.conus404_vars:
            raise ValueError("conus404_vars must contain at least one variable name.")
        self.use_rain_minus_snow = bool(use_rain_minus_snow)
        if self.use_rain_minus_snow and (
            "PREC_ACC_NC" not in self.conus404_vars or "SNOW_ACC_NC" not in self.conus404_vars
        ):
            raise ValueError(
                "use_rain_minus_snow=True requires both 'PREC_ACC_NC' and 'SNOW_ACC_NC' "
                f"in conus404_vars. Got: {self.conus404_vars}"
            )
        self.skip_spatial = skip_spatial

        if self.use_nlcd and nlcd_dir is None:
            raise ValueError("use_nlcd requires nlcd_dir to be set.")
        if skip_spatial and (use_nlcd or dem_dir is not None):
            raise ValueError("skip_spatial=True is incompatible with use_nlcd or dem_dir.")
        basin_data = _load_basin_data(
            basin_data_format=basin_data_format,
            basin_data_file=basin_data_file,
            basin_data_dir=basin_data_dir,
            basin_ids=basin_ids,
        )
        self.segment_ids = np.asarray(
            [_normalize_segment_id(seg_id) for seg_id in basin_data['segment_ids']],
            dtype=str,
        )
        train = (split == 'train')
        train_dates = basin_data['train_dates']
        if train:
            self.basin_x = basin_data['x_trn']
            self.basin_y = basin_data[f'y_{target}_trn']
            self.basin_y_obs = basin_data['y_obs_trn']
            self.basin_y_sim = basin_data['y_sim_trn']
            self.dates = train_dates
        else:
            self.basin_x = basin_data['x_tst']
            self.basin_y = basin_data[f'y_{target}_tst']
            self.basin_y_obs = basin_data['y_obs_tst']
            self.basin_y_sim = basin_data['y_sim_tst']
            self.dates = basin_data['test_dates']

        self.num_basins = len(self.basin_x)
        self.time_length = self.basin_x.shape[1]
        # Names of the basin (tabular) feature columns, in channel order. Used to
        # select a subset of features as the spatial-attention query.
        self.feature_names = list(basin_data.get('feature_names', []))

        self._normalize_basin_features(basin_data=basin_data, train=train)

        # Streaming-mode spatial state. CONUS arrays stay on disk (mmap); only
        # the masks, per-basin meta, and normalization stats are kept in RAM.
        # `self.conus404` is intentionally left None: __getitem__ reads slices
        # via _fetch_conus_window. NLCD is stored compactly as
        # (B, n_years, C, H, W) and indexed by year per __getitem__ call.
        self.conus404 = None
        self.conus404_mask = None
        self.nlcd = None
        self._conus_paths = []                 # parallel to self.segment_ids
        self._conus_mmap_cache = {}            # worker-local, lazy
        self._conus_var_idx = None             # which channels of conus.npy we use
        self._conus_meta_var_names = None
        self._conus_time_index = None          # pre-shift basin time -> CONUS mmap time
        self._pre_shift_year_idx = None        # pre-shift basin time -> nlcd year index
        self.nlcd_year_stack = None            # (B, n_years, C, H, W)
        self.nlcd_n_channels = 0

        if not skip_spatial:
            self._setup_conus_paths(conus404_dir, train_dates=train_dates)

            # Align time (defensive; in normal use these are already equal)
            conus_time = len(self._conus_time_index)
            basin_time = self.time_length
            min_time = min(basin_time, conus_time)
            if conus_time != basin_time:
                print(
                    f"[INFO] Aligning time: basin={basin_time}, CONUS={conus_time} -> {min_time}"
                )
            self.basin_x = self.basin_x[:, :min_time, :]
            self.basin_y = self.basin_y[:, :min_time]
            self.basin_y_obs = self.basin_y_obs[:, :min_time]
            self.basin_y_sim = self.basin_y_sim[:, :min_time]
            self._conus_time_index = self._conus_time_index[:min_time]
            self.time_length = min_time

            # CONUS normalization stats. Computed in a single streaming scan
            # over the training-date subset, regardless of split. Test split
            # reads its own train_dates from basin_data, so behavior matches the
            # eager loader's: stats are always train-derived.
            self._precompute_conus_stats(train_dates=train_dates)

            dates_for_grid = self.dates[:min_time]

            if self.use_nlcd:
                self._load_nlcd_year_stack(dates=dates_for_grid)

            # Flatten mask: (B, H, W) -> (B, H*W). Matches the eager loader's
            # downstream contract.
            if self.conus404_mask.ndim == 3:
                self.conus404_mask = self.conus404_mask.reshape(
                    self.conus404_mask.shape[0], -1
                )

        # Load static DEM per basin (optional)
        self.dem = None
        self.dem_mask = None
        if self.use_dem:
            self._load_dem()

        # Apply gamma_lag_window warmup. After this, basin/labels/dates are shifted
        # forward by gamma_lag_window so the first basin day has L real CONUS days
        # of lookback. CONUS (and NLCD) stay full-length and are read with a
        # window of [start_t : start_t + gamma_lag_window + seq_length] in __getitem__.
        if self.gamma_lag_window > 0:
            if self.gamma_lag_window >= self.time_length:
                raise ValueError(
                    f"gamma_lag_window={self.gamma_lag_window} is >= time_length={self.time_length}; "
                    "no basin days remain after warmup slice."
                )
            self.basin_x = self.basin_x[:, self.gamma_lag_window:, :]
            self.basin_y = self.basin_y[:, self.gamma_lag_window:]
            self.basin_y_obs = self.basin_y_obs[:, self.gamma_lag_window:]
            self.basin_y_sim = self.basin_y_sim[:, self.gamma_lag_window:]
            self.dates = self.dates[self.gamma_lag_window:]
            self.time_length = self.basin_x.shape[1]

    def _normalize_basin_features(self, basin_data, train):
        if train:
            basin_stats_source = self.basin_x
        else:
            basin_stats_source = basin_data['x_trn']
        self.basin_mean = np.nanmean(basin_stats_source, axis=(0, 1), keepdims=True)
        self.basin_std = np.nanstd(basin_stats_source, axis=(0, 1), keepdims=True)
        self.basin_std = np.where(self.basin_std == 0, 1.0, self.basin_std)
        self.basin_x = (self.basin_x - self.basin_mean) / self.basin_std

    # -------------------------------------------------------------------
    # Streaming spatial loaders. CONUS arrays stay on disk (mmap), accessed
    # per-getitem. Stats are precomputed in a single masked-sum pass.

    def _setup_conus_paths(self, conus404_data_path, train_dates):
        """Validate per-basin CONUS folders, load masks, build time/var indexes.

        Populates: self._conus_paths, self.conus404_mask (B, H, W),
        self._conus_time_index (length=basin_time),
        self._conus_var_idx (channels of conus.npy we use),
        self._conus_meta_var_names, self._train_conus_time_index,
        self._conus_extra_channels (lat/lon constants per basin if include_latlon),
        self.conus_y_increasing (all False — n-at-top in npy layout).
        """
        root = Path(conus404_data_path)
        if not root.is_dir():
            raise ValueError(f"CONUS dir not found: {root}")

        self._conus_paths = []
        mask_list = []
        time_index = None
        train_time_index = None
        latlon_per_basin = []                # for include_latlon
        meta_vars_ref = None

        want = np.asarray(self.dates, dtype="datetime64[D]")
        want_train = np.asarray(train_dates, dtype="datetime64[D]")

        for seg_id in self.segment_ids:
            basin_dir = root / f"basin{seg_id}"
            conus_path = basin_dir / "conus.npy"
            mask_path = basin_dir / "mask.npy"
            if not conus_path.exists():
                raise FileNotFoundError(f"Missing CONUS file: {conus_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing CONUS mask: {mask_path}")
            meta = _load_basin_meta(root, seg_id)

            # All basins share the same CONUS date axis (1984-09-30 .. n_days);
            # build the time-index map once from the first basin's meta.
            if time_index is None:
                conus_dates = pd.date_range(
                    meta["date_start"], periods=int(meta["n_days"]), freq="D"
                ).values.astype("datetime64[D]")
                conus_idx = {t: i for i, t in enumerate(conus_dates)}
                missing = [t for t in want if t not in conus_idx]
                if missing:
                    raise ValueError(
                        f"CONUS time missing {len(missing)} dates for split='{self.split}'. "
                        f"Example: {missing[0]}"
                    )
                time_index = np.array([conus_idx[t] for t in want], dtype=int)
                missing_t = [t for t in want_train if t not in conus_idx]
                if missing_t:
                    raise ValueError(
                        f"CONUS time missing {len(missing_t)} train dates. "
                        f"Example: {missing_t[0]}"
                    )
                train_time_index = np.array([conus_idx[t] for t in want_train], dtype=int)
                meta_vars_ref = list(meta["conus_var_names"])
                missing_vars = [v for v in self.conus404_vars if v not in meta_vars_ref]
                if missing_vars:
                    raise ValueError(f"Missing CONUS vars {missing_vars} in {conus_path}")
                self._conus_var_idx = np.array(
                    [meta_vars_ref.index(v) for v in self.conus404_vars], dtype=int
                )
                self._conus_meta_var_names = meta_vars_ref

            # Per-basin lat/lon grids for include_latlon. Read once from meta;
            # broadcast across time in __getitem__.
            if self.include_latlon:
                lat = np.asarray(meta.get("lat_grid"), dtype=np.float32)
                lon = np.asarray(meta.get("lon_grid"), dtype=np.float32)
                if lat.size == 0 or lon.size == 0:
                    raise ValueError(
                        f"include_latlon=True but lat/lon grid missing from meta: {basin_dir}"
                    )
                latlon_per_basin.append(np.stack([lat, lon], axis=0))   # (2, H, W)

            mask_list.append(np.load(mask_path))
            self._conus_paths.append(str(conus_path))

        self.conus404_mask = np.stack(mask_list, axis=0)            # (B, H, W)
        self._conus_time_index = time_index                         # pre-shift basin->mmap
        self._train_conus_time_index = train_time_index
        self._conus_extra_channels = (
            np.stack(latlon_per_basin, axis=0).astype(np.float32) if self.include_latlon else None
        )
        # Kept for downstream code (e.g. _build_same_grid_dem_to_conus_idx).
        self.conus_y_increasing = np.zeros(len(self.segment_ids), dtype=bool)

    def _precompute_conus_stats(self, train_dates):
        """Compute per-channel CONUS train mean/std (masked) in a per-basin
        loop. Materializes one basin's (T_train, C, H, W) slab at a time
        (~70 MB at 4 km), then discards — bit-exact with the prior eager
        loader's sum-over-(0,2,3) reduction so models trained pre- and
        post-refactor see identical normalization."""
        n_channels = len(self.conus404_vars) + (2 if self.include_latlon else 0)
        train_sum = np.zeros(n_channels, dtype=np.float64)
        train_sumsq = np.zeros(n_channels, dtype=np.float64)
        total_cells = 0.0
        train_t_idx = self._train_conus_time_index
        T_train = len(train_t_idx)
        n_vars = len(self.conus404_vars)
        for basin_idx, conus_path in enumerate(self._conus_paths):
            arr_full = np.load(conus_path, mmap_mode="r")           # (n_vars, T, H, W)
            mask = self.conus404_mask[basin_idx]
            mask_hw = (mask > 0).astype(np.float32)
            valid_count = float(mask_hw.sum())
            if valid_count == 0:
                raise ValueError(f"CONUS mask has no valid cells: basin {self.segment_ids[basin_idx]}")
            total_cells += valid_count * T_train

            # Build the per-basin (T_train, C, H, W) slab to match the eager
            # loader's reduction shape exactly.
            channels = [np.asarray(arr_full[v, train_t_idx], dtype=np.float32)
                        for v in self._conus_var_idx]
            if self.use_rain_minus_snow:
                p_out = self.conus404_vars.index("PREC_ACC_NC")
                s_out = self.conus404_vars.index("SNOW_ACC_NC")
                channels[p_out] = np.maximum(channels[p_out] - channels[s_out], 0.0)
            if self.include_latlon:
                base_shape = channels[0].shape                      # (T, H, W)
                lat = np.broadcast_to(self._conus_extra_channels[basin_idx, 0], base_shape)
                lon = np.broadcast_to(self._conus_extra_channels[basin_idx, 1], base_shape)
                channels.extend([lat, lon])
            slab = np.stack(channels, axis=1)                       # (T, C, H, W)
            train_sum += (slab * mask_hw).sum(axis=(0, 2, 3))
            train_sumsq += (np.square(slab) * mask_hw).sum(axis=(0, 2, 3))

        mean = train_sum / total_cells
        var = train_sumsq / total_cells - np.square(mean)
        std = np.sqrt(np.maximum(var, 0.0))
        std = np.where(std == 0, 1.0, std)
        self.conus404_train_mean = mean
        self.conus404_train_std = std

    def _get_conus_mmap(self, basin_idx):
        """Worker-local lazy open. The cache dict survives pickling empty, so
        each DataLoader worker rebuilds its own mmap handles."""
        mm = self._conus_mmap_cache.get(basin_idx)
        if mm is None:
            mm = np.load(self._conus_paths[basin_idx], mmap_mode="r")
            self._conus_mmap_cache[basin_idx] = mm
        return mm

    def _fetch_conus_window(self, basin_idx, spatial_start_t, spatial_end_t):
        """Read one [start:end] window for one basin from mmap and return the
        z-scored, optionally rain-minus-snow-adjusted, optionally lat/lon-
        augmented (T, C, H, W) float32 array.

        spatial_*_t are in pre-shift basin time (i.e. indices into
        self._conus_time_index). The window is mapped to consecutive CONUS days
        via the time-index array.
        """
        time_slice = self._conus_time_index[spatial_start_t:spatial_end_t]
        # In the normal case the basin date range is contiguous, so this is
        # consecutive CONUS days. Slice directly when so (faster mmap path);
        # fall back to fancy indexing if there's a gap.
        if (time_slice[-1] - time_slice[0]) == len(time_slice) - 1:
            s, e = int(time_slice[0]), int(time_slice[-1]) + 1
            time_idx = slice(s, e)
        else:
            time_idx = time_slice

        mm = self._get_conus_mmap(basin_idx)                        # (n_vars, T_full, H, W)
        channels = [
            np.asarray(mm[var_i, time_idx], dtype=np.float32)        # (T, H, W) each
            for var_i in self._conus_var_idx
        ]
        if self.use_rain_minus_snow:
            p_out = self.conus404_vars.index("PREC_ACC_NC")
            s_out = self.conus404_vars.index("SNOW_ACC_NC")
            channels[p_out] = np.maximum(channels[p_out] - channels[s_out], 0.0)
        if self.include_latlon:
            base_shape = channels[0].shape                          # (T, H, W)
            lat = np.broadcast_to(self._conus_extra_channels[basin_idx, 0], base_shape)
            lon = np.broadcast_to(self._conus_extra_channels[basin_idx, 1], base_shape)
            channels.extend([lat, lon])
        arr = np.stack(channels, axis=1)                            # (T, C, H, W)

        # z-score with train stats. Eager loader did float32-arr - float64-mean
        # in numpy (auto-upcasts to float64, then assigned back into a float32
        # tensor). We replicate that to keep bit-exact parity.
        mean = self.conus404_train_mean[None, :, None, None]            # float64
        std = self.conus404_train_std[None, :, None, None]
        arr = ((arr - mean) / std).astype(np.float32, copy=False)
        return arr

    def _load_nlcd_year_stack(self, dates):
        """Load per-basin NLCD as (B, n_years, C, H, W) — one slice per year,
        not per day — and a pre-shift basin-time -> year-idx lookup for fast
        per-getitem indexing.
        """
        if self.conus404_mask is None:
            raise ValueError("CONUS mask must be set before NLCD.")
        # CONUS spatial shape from the mask (B, H, W) before flattening.
        if self.conus404_mask.ndim == 3:
            ny, nx = self.conus404_mask.shape[-2:]
        else:
            # mask already flat; recover shape from any basin's mmap meta
            arr_probe = np.load(self._conus_paths[0], mmap_mode="r")
            ny, nx = arr_probe.shape[-2], arr_probe.shape[-1]
        nlcd_root = Path(self.nlcd_dir)

        # Pre-shift basin-time -> calendar year (1984 folded onto 1985).
        years_for_dates = np.array(
            [(1985 if int(pd.Timestamp(d).year) == 1984 else int(pd.Timestamp(d).year))
             for d in dates],
            dtype=int,
        )

        per_basin = []
        n_channels = None
        n_years = None
        for seg_id in self.segment_ids:
            basin_dir = nlcd_root / f"basin{seg_id}"
            nlcd_path = basin_dir / "nlcd.npy"
            if not nlcd_path.exists():
                raise FileNotFoundError(f"Missing NLCD file: {nlcd_path}")
            meta = _load_basin_meta(nlcd_root, seg_id)
            nlcd_years = list(meta["nlcd_years"])
            year_to_idx = {y: i for i, y in enumerate(nlcd_years)}

            arr_full = np.load(nlcd_path, mmap_mode="r")
            if arr_full.shape[-2:] != (ny, nx):
                raise ValueError(
                    f"NLCD shape {arr_full.shape} does not match CONUS shape {(ny, nx)} "
                    f"for basin {seg_id}."
                )
            missing = sorted({int(y) for y in years_for_dates if int(y) not in year_to_idx})
            if missing:
                raise ValueError(f"NLCD missing years {missing} for basin {seg_id}")

            # Keep only the years actually referenced by self.dates; the date->
            # year-idx lookup below indexes into this subset.
            used_years = sorted({int(y) for y in years_for_dates})
            year_subset_idx = np.array([year_to_idx[y] for y in used_years], dtype=int)
            stack = np.asarray(arr_full[year_subset_idx], dtype=np.uint8)   # (n_used_y, C, H, W)
            if n_channels is None:
                n_channels = stack.shape[1]
                n_years = stack.shape[0]
                self._nlcd_used_years = used_years
                self._nlcd_year_to_idx = {y: i for i, y in enumerate(used_years)}
            per_basin.append(stack)

        self.nlcd_year_stack = np.stack(per_basin, axis=0)              # (B, n_used_y, C, H, W) uint8
        self.nlcd_n_channels = int(n_channels)
        self._pre_shift_year_idx = np.array(
            [self._nlcd_year_to_idx[int(y)] for y in years_for_dates], dtype=int
        )

    def _load_dem(self):
        """Load per-basin DEM + mask from the npy layout.

        dem_mask_dir is accepted for back-compat but is ignored — the mask now
        lives next to dem.npy in each basin folder.
        """
        dem_dir_path = Path(self.dem_dir)
        if not dem_dir_path.is_dir():
            raise ValueError(f"DEM dir not found: {dem_dir_path}")
        dem_list = []
        mask_list = []
        for seg_id in self.segment_ids:
            basin_dir = dem_dir_path / f"basin{seg_id}"
            dem_path = basin_dir / "dem.npy"
            mask_path = basin_dir / "mask.npy"
            if not dem_path.exists():
                raise FileNotFoundError(f"Missing DEM file: {dem_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing DEM mask: {mask_path}")
            dem_data = np.load(dem_path).astype(np.float32)         # (C_dem, H, W) N-at-top
            dem_mask = np.load(mask_path).astype(np.float32)        # (H, W)        N-at-top
            if dem_mask.shape != dem_data.shape[1:]:
                raise ValueError(
                    f"DEM mask shape {dem_mask.shape} does not match DEM grid {dem_data.shape[1:]} "
                    f"for basin {seg_id}."
                )
            # Strict validation: flow-path distance (band-2) must be finite on DEM-valid cells.
            # NaN cells in the mask should already be filled by the aggregation step
            # (see data_extraction/aggregate_dem_to_4km.py). If this fires, the DEM source
            # is out of date — re-run aggregate_dem_to_4km.py then convert_gridded_to_npy.py.
            if dem_data.shape[0] >= 2:
                flow_band = dem_data[1]
                invalid_flow = (dem_mask > 0) & (~np.isfinite(flow_band))
                if np.any(invalid_flow):
                    n_bad = int(np.sum(invalid_flow))
                    raise ValueError(
                        f"Non-finite DEM flow-path values found in DEM-valid cells for basin {seg_id}: "
                        f"{n_bad} pixels. Re-run data_extraction/aggregate_dem_to_4km.py."
                    )
            dem_list.append(dem_data)
            mask_list.append(dem_mask)

        self.dem = np.stack(dem_list, axis=0)              # [basin, C_dem, H, W]
        self.dem_mask = np.stack(mask_list, axis=0)        # [basin, H, W]
        # DEM .npy is north-at-top everywhere (matches the .tif source). Kept
        # as an array for _build_same_grid_dem_to_conus_idx's row-flip logic.
        self.dem_north_up = np.ones(len(self.segment_ids), dtype=bool)

        self._normalize_dem()
        self._print_dem_file_manifest()

    def _print_dem_file_manifest(self):
        print(
            f"[INFO] DEM loaded for split='{self.split}': "
            f"{self.num_basins} basin file(s), dem_dir={Path(self.dem_dir).resolve()}"
        )

    def _build_same_grid_dem_to_conus_idx(self, basin_idx, dem_hw, conus_hw):
        """Build DEM->CONUS map for same-grid or different-grid DEM/CONUS.

        DEM pixels are mapped to CONUS cell indices using row/col scaling.
        If DEM and CONUS row orders differ, DEM rows are flipped before mapping.
        """
        dem_h, dem_w = dem_hw
        conus_h, conus_w = conus_hw

        conus_mask = self.conus404_mask[basin_idx]
        if conus_mask.ndim == 1:
            if conus_mask.size != conus_h * conus_w:
                raise ValueError(
                    f"CONUS mask length {conus_mask.size} does not match grid {(conus_h, conus_w)} "
                    f"for basin {basin_idx}."
                )
            conus_mask = conus_mask.reshape(conus_h, conus_w)
        elif conus_mask.shape != (conus_h, conus_w):
            raise ValueError(
                f"CONUS mask shape {conus_mask.shape} does not match grid {(conus_h, conus_w)} "
                f"for basin {basin_idx}."
            )
        conus_mask = conus_mask > 0

        dem_mask = self.dem_mask[basin_idx]
        if dem_mask.shape != (dem_h, dem_w):
            raise ValueError(
                f"DEM mask shape {dem_mask.shape} does not match DEM grid {(dem_h, dem_w)} "
                f"for basin {basin_idx}."
            )

        # Decide whether DEM rows should map with a vertical flip to match CONUS tensor row order.
        flipped = False
        if hasattr(self, "conus_y_increasing") and hasattr(self, "dem_north_up"):
            if basin_idx < len(self.conus_y_increasing) and basin_idx < len(self.dem_north_up):
                flipped = bool(self.conus_y_increasing[basin_idx] == self.dem_north_up[basin_idx])

        dem_rows = np.arange(dem_h, dtype=np.float64)
        if flipped:
            dem_rows = (dem_h - 1) - dem_rows
        row_to_conus = np.floor(dem_rows * (conus_h / float(dem_h))).astype(np.int64)
        row_to_conus = np.clip(row_to_conus, 0, conus_h - 1)

        dem_cols = np.arange(dem_w, dtype=np.float64)
        col_to_conus = np.floor(dem_cols * (conus_w / float(dem_w))).astype(np.int64)
        col_to_conus = np.clip(col_to_conus, 0, conus_w - 1)

        idx = (row_to_conus[:, None] * conus_w + col_to_conus[None, :]).astype(np.int64)

        conus_mask_flat = conus_mask.reshape(-1)
        mapped_valid_conus = conus_mask_flat[idx]
        valid_on_dem = (dem_mask > 0)
        valid_mapping = valid_on_dem & mapped_valid_conus
        idx = idx.copy()
        idx[~valid_mapping] = -1

        if not hasattr(self, "_same_grid_map_debug_printed"):
            mode = "flipud" if flipped else "identity"
            print(
                f"[DEBUG] Auto DEM->CONUS mapping: mode={mode}, dem_grid={dem_h}x{dem_w}, "
                f"conus_grid={conus_h}x{conus_w}"
            )
            self._same_grid_map_debug_printed = True

        return idx

    def _normalize_dem(self):
        num_basins, num_channels, _, _ = self.dem.shape
        for ch in range(num_channels):
            valid = (self.dem_mask > 0) & np.isfinite(self.dem[:, ch])
            if np.any(valid):
                dem_mean = float(np.mean(self.dem[:, ch][valid]))
                dem_std = float(np.std(self.dem[:, ch][valid]))
            else:
                dem_mean = float(np.nanmean(self.dem[:, ch]))
                dem_std = float(np.nanstd(self.dem[:, ch]))
            if dem_std == 0 or not np.isfinite(dem_std):
                dem_std = 1.0
            self.dem[:, ch] = (self.dem[:, ch] - dem_mean) / dem_std

    def _print_dem_debug(self):
        dem_feature = self.dem[0]  # [C, H, W]
        dem_mask = self.dem_mask[0]
        # Base CONUS grid shape for reference.
        conus_h = self.conus404.shape[3] if self.conus404 is not None else 0
        conus_w = self.conus404.shape[4] if self.conus404 is not None else 0
        dem_h, dem_w = dem_feature.shape[1:]
        valid_mask = dem_mask > 0
        if np.any(valid_mask):
            dem_min = float(np.nanmin(dem_feature[0][valid_mask]))
            dem_max = float(np.nanmax(dem_feature[0][valid_mask]))
            dem_mean = float(np.nanmean(dem_feature[0][valid_mask]))
            mask_cov = float(np.mean(valid_mask))
        else:
            dem_min = float("nan")
            dem_max = float("nan")
            dem_mean = float("nan")
            mask_cov = 0.0
        print(
            f"[DEBUG] DEM loaded (separate): dem channels={self.dem.shape[1]}, "
            f"dem_grid={dem_h}x{dem_w}, conus_grid={conus_h}x{conus_w}, "
            f"mask coverage={mask_cov:.3f}, dem(min/mean/max)={dem_min:.3f}/{dem_mean:.3f}/{dem_max:.3f}"
        )
        self._debug_printed = True

    def __getstate__(self):
        """Drop the mmap handle cache before pickling so DataLoader workers
        each rebuild their own."""
        state = self.__dict__.copy()
        state["_conus_mmap_cache"] = {}
        return state

    def __len__(self):
        num_complete_chunks = self.time_length // self.seq_length
        return num_complete_chunks * self.num_basins

    def __getitem__(self, index):
        time_chunk_idx = index // self.num_basins
        basin_idx = index % self.num_basins

        start_t = time_chunk_idx * self.seq_length
        end_t = start_t + self.seq_length

        basin_feature = self.basin_x[basin_idx, start_t:end_t, :]
        label = self.basin_y[basin_idx, start_t:end_t]
        simulation = self.basin_y_sim[basin_idx, start_t:end_t]

        basin_feature = torch.tensor(basin_feature, dtype=torch.float32).unsqueeze(1)  # [seq, 1, feat]
        label = torch.tensor(label, dtype=torch.float32).unsqueeze(1)
        simulation = torch.tensor(simulation, dtype=torch.float32).unsqueeze(1)

        if self.skip_spatial:
            return (basin_feature, torch.zeros(1), torch.zeros(1), label, simulation, basin_idx)

        # Spatial range covers the warmup lookback before basin start_t.
        # When gamma_lag_window=0 this collapses to [start_t : end_t] (no warmup).
        # Indexing maps from basin (post-slice) time to CONUS (pre-slice) time:
        # basin_idx start_t corresponds to CONUS index (start_t + gamma_lag_window),
        # so we read CONUS [start_t : start_t + gamma_lag_window + seq_length].
        spatial_start_t = start_t
        spatial_end_t = start_t + self.gamma_lag_window + self.seq_length

        conus_mask = self.conus404_mask[basin_idx]
        # Streaming fetch: pulls only this window from the mmap, applies z-score
        # (and rain-minus-snow, lat/lon) on the way out.
        spatial_np = self._fetch_conus_window(basin_idx, spatial_start_t, spatial_end_t)
        spatial_feature = torch.from_numpy(spatial_np)
        spatial_feature = torch.nan_to_num(spatial_feature, nan=0.0)
        spatial_mask = torch.tensor(conus_mask, dtype=torch.float32)  # [num_grids]

        if self.use_nlcd and self.nlcd_year_stack is not None:
            # Per-day NLCD = per-year onehot expanded over the seq window.
            year_idx_window = self._pre_shift_year_idx[spatial_start_t:spatial_end_t]
            nlcd_feature = self.nlcd_year_stack[basin_idx, year_idx_window]    # (T, C, H, W) uint8
            nlcd_feature = torch.from_numpy(nlcd_feature.astype(np.float32))
            nlcd_feature = torch.nan_to_num(nlcd_feature, nan=0.0)
            spatial_feature = torch.cat([spatial_feature, nlcd_feature], dim=1)

        if not self.use_dem:
            return (basin_feature, spatial_feature, spatial_mask, label, simulation, basin_idx)

        dem_feature_out = torch.tensor(self.dem[basin_idx], dtype=torch.float32)  # [C_dem, H, W]
        dem_hw = tuple(dem_feature_out.shape[1:])
        conus_hw = tuple(spatial_feature.shape[2:])
        dem_to_conus_np = self._build_same_grid_dem_to_conus_idx(basin_idx, dem_hw, conus_hw)
        # Mapping tensor: [H_dem, W_dem], value = flat CONUS cell index or -1.
        dem_to_conus_out = torch.tensor(dem_to_conus_np, dtype=torch.int64)
        if dem_to_conus_out.shape != dem_feature_out.shape[1:]:
            raise ValueError(
                f"DEM->CONUS map shape {dem_to_conus_out.shape} does not match DEM shape "
                f"{dem_feature_out.shape[1:]} for basin {basin_idx}."
            )

        return (
            basin_feature, spatial_feature, spatial_mask, label, simulation, basin_idx,
            dem_feature_out, dem_to_conus_out,
        )


def _build_train_subset_indices(dataset, train_fraction, train_subset_seed):
    train_fraction = float(train_fraction)
    if not (0.0 < train_fraction <= 1.0):
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}.")
    if train_fraction >= 1.0:
        return None

    num_basins = int(dataset.num_basins)
    num_chunks = int(dataset.time_length // dataset.seq_length)
    if num_basins <= 0 or num_chunks <= 0:
        raise ValueError(
            f"Cannot subsample empty training dataset: num_basins={num_basins}, "
            f"num_chunks={num_chunks}."
        )

    n_keep_chunks = max(1, int(round(num_chunks * train_fraction)))
    n_keep_chunks = min(n_keep_chunks, num_chunks)
    rng = np.random.default_rng(int(train_subset_seed))
    keep_chunks = np.sort(rng.choice(num_chunks, size=n_keep_chunks, replace=False))
    indices = [
        int(chunk_idx * num_basins + basin_idx)
        for chunk_idx in keep_chunks
        for basin_idx in range(num_basins)
    ]
    print(
        "[INFO] Train sparsity: "
        f"fraction={train_fraction:g}, seed={train_subset_seed}, "
        f"chunks={n_keep_chunks}/{num_chunks}, samples={len(indices)}/{len(dataset)}"
    )
    return indices


def get_basin_dataloaders(
    basin_data_file,
    conus404_dir,
    basin_data_format='npz',
    basin_data_dir=None,
    batch_size=4,
    num_workers=0,
    target='obs',
    seq_length=180,
    basin_ids=None,
    include_latlon=False,
    conus404_vars=None,
    use_rain_minus_snow=False,
    mask_dir=None,
    dem_dir=None,
    dem_mask_dir=None,
    use_nlcd=False,
    nlcd_dir=None,
    skip_spatial=False,
    gamma_lag_window=0,
    train_fraction=1.0,
    train_subset_seed=21,
):
    train_dataset = BasinDataset(
        basin_data_file=basin_data_file,
        conus404_dir=conus404_dir,
        basin_data_format=basin_data_format,
        basin_data_dir=basin_data_dir,
        split='train',
        target=target,
        seq_length=seq_length,
        basin_ids=basin_ids,
        include_latlon=include_latlon,
        conus404_vars=conus404_vars,
        use_rain_minus_snow=use_rain_minus_snow,
        mask_dir=mask_dir,
        dem_dir=dem_dir,
        dem_mask_dir=dem_mask_dir,
        use_nlcd=use_nlcd,
        nlcd_dir=nlcd_dir,
        skip_spatial=skip_spatial,
        gamma_lag_window=gamma_lag_window,
    )

    test_dataset = BasinDataset(
        basin_data_file=basin_data_file,
        conus404_dir=conus404_dir,
        basin_data_format=basin_data_format,
        basin_data_dir=basin_data_dir,
        split='test',
        target=target,
        seq_length=seq_length,
        basin_ids=basin_ids,
        include_latlon=include_latlon,
        conus404_vars=conus404_vars,
        use_rain_minus_snow=use_rain_minus_snow,
        mask_dir=mask_dir,
        dem_dir=dem_dir,
        dem_mask_dir=dem_mask_dir,
        use_nlcd=use_nlcd,
        nlcd_dir=nlcd_dir,
        skip_spatial=skip_spatial,
        gamma_lag_window=gamma_lag_window,
    )

    train_subset_indices = _build_train_subset_indices(
        train_dataset,
        train_fraction=train_fraction,
        train_subset_seed=train_subset_seed,
    )
    if train_subset_indices is None:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=SubsetRandomSampler(train_subset_indices),
            num_workers=num_workers
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader
