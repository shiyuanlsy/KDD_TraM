"""
Basin-level multi-modal model with per-basin grid inputs.
Supports variable grid sizes via padding + mask.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


PATTERN_NAMES = ("dilution", "enrichment", "chemostasis")


class CONUSGridEncoder(nn.Module):
    """
    CNN to extract features from 2D spatial grid
    Input:  [batch, in_channels, height, width]
    Output: [batch, out_channels, height, width]
    """
    def __init__(self, in_channels=3, out_channels=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return x


class ScaledGammaTemporalAggregator(nn.Module):
    """
    Per-cell temporal aggregation over a fixed lag window.
    For each CONUS cell and channel, predicts gamma(shape, scale) from a history
    summary and uses channel-specific lag curves to build day-by-day weights.
    """
    def __init__(self, feature_dim, lag_window, hidden_dim=64, pre_nn_hidden_dim=0):
        super().__init__()
        if lag_window <= 0:
            raise ValueError("lag_window must be positive for ScaledGammaTemporalAggregator.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if pre_nn_hidden_dim < 0:
            raise ValueError("pre_nn_hidden_dim must be >= 0.")
        self.feature_dim = feature_dim
        self.lag_window = lag_window
        self.history_length = lag_window + 1
        self.pre_nn_hidden_dim = pre_nn_hidden_dim
        self.hidden_dim = hidden_dim
        self.pre_nn = None
        if self.pre_nn_hidden_dim > 0:
            self.pre_nn = nn.Sequential(
                nn.Linear(feature_dim, pre_nn_hidden_dim),
                nn.ReLU(),
                nn.Linear(pre_nn_hidden_dim, feature_dim),
                nn.ReLU(),
            )
        # Shared trunk sees all-channel history summary, then channel-specific
        # heads output (alpha, theta) for each channel.
        self.summary_encoder = nn.Sequential(
            nn.Linear(feature_dim * 3, hidden_dim),
            nn.ReLU(),
        )
        self.channel_param_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, 2) for _ in range(feature_dim)]
        )
        lag_days = torch.arange(self.history_length, dtype=torch.float32)
        self.register_buffer("lag_days", lag_days, persistent=False)

    def _collect_history(self, grid_features_seq, t):
        """
        grid_features_seq: [B, T, C, H, W]
        Returns history in Day0..DayL order: [B, L+1, C, H, W]
        """
        history_indices = [max(t - lag, 0) for lag in range(self.history_length)]
        return grid_features_seq[:, history_indices, :, :, :]

    def _history_to_tokens(self, history):
        """
        history: [B, L+1, C, H, W]
        returns: [B, N, L+1, C], where N=H*W
        """
        batch_size, history_length, channels, height, width = history.shape
        # [B, L, C, H, W] -> [B, N, L, C], where N=H*W.
        history_tokens = history.permute(0, 3, 4, 1, 2).reshape(
            batch_size, height * width, history_length, channels
        )
        if self.pre_nn is not None:
            history_tokens = self.pre_nn(history_tokens)
        return history_tokens

    def _build_summary(self, history_tokens):
        """
        history_tokens: [B, N, L+1, C]
        summary: [B, N, 3C]
        """
        day0 = history_tokens[:, :, 0, :]
        hist_mean = history_tokens.mean(dim=2)
        hist_std = history_tokens.std(dim=2, unbiased=False)
        return torch.cat([day0, hist_mean, hist_std], dim=-1)

    def _predict_gamma_logits(self, summary, batch_size, num_cells, channels):
        """
        summary: [B, N, 3C]
        alpha_logits/theta_logits: [B, N, C]
        """
        if channels != self.feature_dim:
            raise ValueError(
                f"Input channel count {channels} does not match aggregator feature_dim {self.feature_dim}."
            )
        shared = self.summary_encoder(summary)  # [B, N, hidden]
        head_outputs = [head(shared) for head in self.channel_param_heads]  # C x [B, N, 2]
        params = torch.stack(head_outputs, dim=2)  # [B, N, C, 2]
        if params.shape != (batch_size, num_cells, channels, 2):
            raise ValueError(
                f"Unexpected channel-head output shape {tuple(params.shape)}; "
                f"expected {(batch_size, num_cells, channels, 2)}."
            )
        alpha_logits = params[..., 0]
        theta_logits = params[..., 1]
        return alpha_logits, theta_logits

    def _expand_prior(self, prior, batch_size, num_cells, channels, dtype, device, name):
        if prior is None:
            return None
        if prior.ndim == 2:
            if prior.shape != (batch_size, num_cells):
                raise ValueError(
                    f"{name} shape {tuple(prior.shape)} does not match {(batch_size, num_cells)}."
                )
            prior = prior.unsqueeze(-1)
        elif prior.ndim == 3:
            if prior.shape != (batch_size, num_cells, channels):
                raise ValueError(
                    f"{name} shape {tuple(prior.shape)} does not match "
                    f"{(batch_size, num_cells, channels)}."
                )
        else:
            raise ValueError(f"{name} must have ndim 2 or 3, got ndim={prior.ndim}.")
        return prior.to(device=device, dtype=dtype)

    def _predict_gamma_params(self, summary, batch_size, num_cells, channels,
                              alpha_prior=None, theta_prior=None):
        """
        summary: [B, N, 3C]
        alpha/theta: [B, N, C]
        """
        alpha_logits, theta_logits = self._predict_gamma_logits(
            summary=summary,
            batch_size=batch_size,
            num_cells=num_cells,
            channels=channels,
        )
        alpha_prior_t = self._expand_prior(
            alpha_prior, batch_size, num_cells, channels,
            dtype=alpha_logits.dtype, device=alpha_logits.device, name="alpha_prior"
        )
        theta_prior_t = self._expand_prior(
            theta_prior, batch_size, num_cells, channels,
            dtype=theta_logits.dtype, device=theta_logits.device, name="theta_prior"
        )
        if alpha_prior_t is not None:
            alpha_logits = alpha_logits + alpha_prior_t
        if theta_prior_t is not None:
            theta_logits = theta_logits + theta_prior_t
        alpha = F.softplus(alpha_logits) + 1e-4  # [B, N, C]
        theta = F.softplus(theta_logits) + 1e-4  # [B, N, C]
        return alpha, theta

    def step_logit_components(self, grid_features_seq, t, alpha_prior=None, theta_prior=None):
        """
        Inspect raw/fused gamma logits for debugging.
        Returns dict with keys:
          alpha_logits_raw, theta_logits_raw: [B, N, C]
          alpha_prior, theta_prior: [B, N, C] or None
          alpha_logits_fused, theta_logits_fused: [B, N, C]
          height, width
        """
        history = self._collect_history(grid_features_seq, t)  # [B, L+1, C, H, W]
        batch_size, history_length, channels, height, width = history.shape
        if history_length != self.history_length:
            raise ValueError(
                f"Expected history length {self.history_length}, got {history_length}."
            )
        history_tokens = self._history_to_tokens(history)
        summary = self._build_summary(history_tokens)
        alpha_logits_raw, theta_logits_raw = self._predict_gamma_logits(
            summary=summary,
            batch_size=batch_size,
            num_cells=height * width,
            channels=channels,
        )

        alpha_prior_t = self._expand_prior(
            alpha_prior, batch_size, height * width, channels,
            dtype=alpha_logits_raw.dtype, device=alpha_logits_raw.device, name="alpha_prior"
        )
        theta_prior_t = self._expand_prior(
            theta_prior, batch_size, height * width, channels,
            dtype=theta_logits_raw.dtype, device=theta_logits_raw.device, name="theta_prior"
        )
        alpha_logits_fused = alpha_logits_raw
        theta_logits_fused = theta_logits_raw
        if alpha_prior_t is not None:
            alpha_logits_fused = alpha_logits_fused + alpha_prior_t
        if theta_prior_t is not None:
            theta_logits_fused = theta_logits_fused + theta_prior_t

        return {
            "alpha_logits_raw": alpha_logits_raw,
            "theta_logits_raw": theta_logits_raw,
            "alpha_prior": alpha_prior_t,
            "theta_prior": theta_prior_t,
            "alpha_logits_fused": alpha_logits_fused,
            "theta_logits_fused": theta_logits_fused,
            "height": height,
            "width": width,
        }

    def _gamma_weights(self, alpha, theta):
        """
        alpha/theta: [B, N, C]
        lag_weights: [B, N, C, L+1]
        """
        lag_days = self.lag_days.to(device=alpha.device, dtype=alpha.dtype)
        lag_x = (lag_days + 1.0).view(1, 1, 1, -1)  # Day0->1, Day1->2, ...

        # Gamma log-pdf over discrete lag points, normalized with softmax.
        log_pdf = (
            (alpha.unsqueeze(-1) - 1.0) * torch.log(lag_x)
            - lag_x / theta.unsqueeze(-1)
            - alpha.unsqueeze(-1) * torch.log(theta.unsqueeze(-1))
            - torch.lgamma(alpha.unsqueeze(-1))
        )
        lag_weights = torch.softmax(log_pdf, dim=-1)  # [B, N, C, L+1]
        return lag_weights

    def step_params(self, grid_features_seq, t, alpha_prior=None, theta_prior=None):
        """
        Build gamma params/weights for one day t.
        Returns:
            alpha: [B, N, C]
            theta: [B, N, C]
            lag_weights: [B, N, C, L+1]
            history_tokens: [B, N, L+1, C]
            height, width
        """
        history = self._collect_history(grid_features_seq, t)  # [B, L+1, C, H, W]
        batch_size, history_length, channels, height, width = history.shape
        if history_length != self.history_length:
            raise ValueError(
                f"Expected history length {self.history_length}, got {history_length}."
            )
        history_tokens = self._history_to_tokens(history)
        summary = self._build_summary(history_tokens)
        alpha, theta = self._predict_gamma_params(
            summary=summary,
            batch_size=batch_size,
            num_cells=height * width,
            channels=channels,
            alpha_prior=alpha_prior,
            theta_prior=theta_prior,
        )
        lag_weights = self._gamma_weights(alpha, theta)
        return alpha, theta, lag_weights, history_tokens, height, width

    def forward_step(self, grid_features_seq, t, alpha_prior=None, theta_prior=None):
        """
        Build scaled-gamma aggregated CONUS features for one day t.
        Returns: [B, C, H, W]
        """
        _, _, lag_weights, history_tokens, height, width = self.step_params(
            grid_features_seq, t, alpha_prior=alpha_prior, theta_prior=theta_prior
        )
        batch_size = history_tokens.shape[0]
        channels = history_tokens.shape[-1]

        # Channel-specific temporal aggregation:
        # lag_weights:   [B, N, C, L]
        # history_tokens:[B, N, L, C] -> [B, N, C, L]
        history_tokens_cl = history_tokens.permute(0, 1, 3, 2)
        aggregated_tokens = (lag_weights * history_tokens_cl).sum(dim=-1)  # [B, N, C]
        aggregated = aggregated_tokens.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
        return aggregated


class HydroConnectivityBias(nn.Module):
    """Per-cell learnable hydrologic connectivity bias for grid->basin attention.

    Estimates a connectivity score for each CONUS cell from hydrologic and
    terrain/land-cover context: soil moisture (dynamic), z-scored elevation,
    z-scored flow-path distance, and the NLCD embedding. The score is tanh-bounded
    and scaled by a learned positive gain, then added as a residual term to the
    attention logits.

    The final layer is zero-initialised so the bias is exactly 0 at init: the model
    starts as the unbiased baseline and learns connectivity from there.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.score_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)
        # Learned global gain on the tanh-bounded score (kept positive via softplus).
        self.gain_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: [B, N, in_dim] -> bounded residual bias [B, N]."""
        score = self.score_head(feats).squeeze(-1)  # [B, N]
        gain = F.softplus(self.gain_raw)
        return gain * torch.tanh(score)


class PatternMediatedAttentionBias(nn.Module):
    """Query-conditioned salinity response pattern bias for CONUS attention.

    The basin query is projected to a compact demand distribution over three
    response patterns: dilution, enrichment, and chemostasis. Each CONUS cell's
    supply features are projected to independent strengths for the same patterns.
    Demand/supply compatibility uses a fixed matrix: dilution and enrichment
    oppose one another, while chemostasis is compatible with itself and neutral
    to the two directional patterns. The matrix is a buffer, not a learnable
    parameter.
    """

    def __init__(
        self,
        query_dim: int,
        supply_in_dim: int,
        hidden_dim: int = 32,
        pattern_dim: int = len(PATTERN_NAMES),
        demand_temperature: float = 1.0,
    ):
        super().__init__()
        if pattern_dim != len(PATTERN_NAMES):
            raise ValueError(
                f"PatternMediatedAttentionBias expects pattern_dim={len(PATTERN_NAMES)}."
            )
        if demand_temperature <= 0:
            raise ValueError("demand_temperature must be > 0.")
        self.pattern_dim = pattern_dim
        self.demand_temperature = float(demand_temperature)
        self.demand_proj = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pattern_dim),
        )
        self.supply_proj = nn.Sequential(
            nn.Linear(supply_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pattern_dim),
        )
        contrast = torch.eye(pattern_dim, dtype=torch.float32)
        contrast[0, 1] = -1.0
        contrast[1, 0] = -1.0
        self.register_buffer("pattern_contrast", contrast)
        self.gain_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, query_token: torch.Tensor, supply_features: torch.Tensor):
        """Return additive bias plus pattern diagnostics.

        query_token:     [B, 1, query_dim]
        supply_features: [B, N, supply_in_dim]
        """
        demand_logits = self.demand_proj(query_token) / self.demand_temperature
        demand = torch.softmax(demand_logits, dim=-1)                  # [B, 1, P]
        supply = torch.sigmoid(self.supply_proj(supply_features))      # [B, N, P]
        compat = torch.matmul(demand, self.pattern_contrast)           # [B, 1, P]
        bias = torch.matmul(compat, supply.transpose(1, 2)).squeeze(1) # [B, N]
        gain = F.softplus(self.gain_raw)
        return gain * torch.tanh(bias), demand, supply


class BasinMultiModalLSTM_BasinQuery(nn.Module):
    """
    Basin-level multi-modal LSTM.
    Uses basin features at time t as the spatial-attention query (instead of h_{t-1}).
    """
    uses_spatial = True

    def __init__(
        self,
        basin_input_size,
        grid_feature_dim=3,
        dem_feature_dim=0,
        conus_feature_dim=None,
        basin_hidden_size=256,
        grid_hidden_size=32,
        lstm_layers=1,
        output_size=1,
        dropout=0.3,
        enable_hydro_connectivity_bias=False,
        attention_bias_type="hydro_connectivity",
        hydro_conn_hidden_dim=32,
        pattern_demand_temperature=1.0,
        pattern_attention_mix_alpha=0.0,
        soil_moisture_channel_idx=None,
        query_feature_indices=None,
        pattern_demand_feature_indices=None,
        pattern_demand_context_channel_indices=None,
        history_mechanism="direct",
        lag_window=0,
        scaled_gamma_hidden_dim=64,
        scaled_gamma_pre_nn_hidden_dim=0,
        scaled_gamma_dem_prior_mode="none",
        temporal_model="lstm",
        nlcd_feature_dim=0,
    ):
        super().__init__()
        self.basin_input_size = basin_input_size
        self.grid_feature_dim = grid_feature_dim
        # NLCD-as-salt-source: when present, NLCD is pulled out of the merged grid tensor
        # and combined with the per-cell CONUS feature via a separate encoder + 1x1 proj
        # (fused = proj([CNN(CONUS), encoder(NLCD)])), not fed as raw CNN input channels.
        self.nlcd_separate = nlcd_feature_dim > 0
        self.nlcd_feature_dim = nlcd_feature_dim if self.nlcd_separate else 0
        # channels into the CONUS CNN + gamma (NLCD pulled out when present)
        self._cnn_in = grid_feature_dim - self.nlcd_feature_dim
        self.dem_feature_dim = dem_feature_dim
        self.basin_hidden_size = basin_hidden_size
        self.grid_hidden_size = grid_hidden_size
        self.lstm_layers = lstm_layers
        self.output_size = output_size
        self.dropout_rate = dropout
        self.enable_hydro_connectivity_bias = bool(enable_hydro_connectivity_bias)
        if attention_bias_type not in ("hydro_connectivity", "pattern"):
            raise ValueError("attention_bias_type must be 'hydro_connectivity' or 'pattern'.")
        self.attention_bias_type = attention_bias_type
        self.hydro_conn_hidden_dim = hydro_conn_hidden_dim
        if pattern_demand_temperature <= 0:
            raise ValueError("pattern_demand_temperature must be > 0.")
        self.pattern_demand_temperature = float(pattern_demand_temperature)
        if not 0.0 <= pattern_attention_mix_alpha <= 1.0:
            raise ValueError("pattern_attention_mix_alpha must be in [0, 1].")
        if pattern_attention_mix_alpha > 0 and (
            not self.enable_hydro_connectivity_bias or self.attention_bias_type != "pattern"
        ):
            raise ValueError(
                "pattern_attention_mix_alpha > 0 requires the pattern attention bias."
            )
        self.pattern_attention_mix_alpha = float(pattern_attention_mix_alpha)
        self.soil_moisture_channel_idx = soil_moisture_channel_idx
        self.history_mechanism = history_mechanism
        self.lag_window = lag_window
        self.scaled_gamma_hidden_dim = scaled_gamma_hidden_dim
        self.scaled_gamma_pre_nn_hidden_dim = scaled_gamma_pre_nn_hidden_dim
        self.scaled_gamma_dem_prior_mode = scaled_gamma_dem_prior_mode
        self.temporal_model = temporal_model
        if self.lag_window < 0:
            raise ValueError("lag_window must be >= 0.")
        if self.history_mechanism not in ("direct", "scaled-gamma"):
            raise ValueError("history_mechanism must be 'direct' or 'scaled-gamma'.")
        if self.temporal_model not in ("lstm", "mlp"):
            raise ValueError("temporal_model must be 'lstm' or 'mlp'.")
        if self.scaled_gamma_dem_prior_mode not in ("none", "flowpath"):
            raise ValueError(
                "scaled_gamma_dem_prior_mode must be 'none' or 'flowpath'."
            )
        self.temporal_aggregator = None
        if self.history_mechanism == "scaled-gamma" and self.lag_window > 0:
            self.temporal_aggregator = ScaledGammaTemporalAggregator(
                feature_dim=self._cnn_in,
                lag_window=lag_window,
                hidden_dim=scaled_gamma_hidden_dim,
                pre_nn_hidden_dim=scaled_gamma_pre_nn_hidden_dim,
            )
        # Flowpath prior scales for scaled-gamma logits:
        # alpha_logit += a * flow_z, theta_logit += b * flow_z
        self.scaled_gamma_alpha_prior_scale = None
        self.scaled_gamma_theta_prior_scale = None
        if self.temporal_aggregator is not None and self.scaled_gamma_dem_prior_mode == "flowpath":
            self.scaled_gamma_alpha_prior_scale = nn.Parameter(torch.tensor(0.5))
            self.scaled_gamma_theta_prior_scale = nn.Parameter(torch.tensor(1.0))

        self.grid_encoder = CONUSGridEncoder(
            in_channels=self._cnn_in,
            out_channels=grid_hidden_size
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=grid_hidden_size,
            num_heads=4,
            batch_first=True,
            kdim=grid_hidden_size,
            vdim=grid_hidden_size
        )

        # Spatial-attention query. By default the full basin feature vector is used,
        # but a subset of features can be selected (query_feature_indices) so the query
        # reflects only the daily drivers that should steer which grid cells matter.
        # The prediction head always sees the full feature vector.
        if query_feature_indices is None:
            self.register_buffer("query_feature_indices", None, persistent=False)
            query_input_size = basin_input_size
        else:
            idx = torch.as_tensor(list(query_feature_indices), dtype=torch.long)
            self.register_buffer("query_feature_indices", idx, persistent=False)
            query_input_size = int(idx.numel())
        self.query_proj = nn.Linear(query_input_size, grid_hidden_size)

        # Pattern demand can use a richer basin feature view than the lean spatial
        # attention query. By default it sees all basin features.
        if pattern_demand_feature_indices is None:
            self.register_buffer("pattern_demand_feature_indices", None, persistent=False)
            pattern_demand_input_size = basin_input_size
        else:
            idx = torch.as_tensor(list(pattern_demand_feature_indices), dtype=torch.long)
            self.register_buffer("pattern_demand_feature_indices", idx, persistent=False)
            pattern_demand_input_size = int(idx.numel())
        if pattern_demand_context_channel_indices is not None:
            context_idx = torch.as_tensor(pattern_demand_context_channel_indices, dtype=torch.long).flatten()
            if context_idx.numel() == 0:
                self.register_buffer("pattern_demand_context_channel_indices", None, persistent=False)
                self.pattern_demand_context_size = 0
            else:
                bad = context_idx[(context_idx < 0) | (context_idx >= self._cnn_in)]
                if bad.numel() > 0:
                    raise ValueError(
                        f"pattern_demand_context_channel_indices contains out-of-range "
                        f"indices {bad.tolist()} for dynamic CONUS channels [0, {self._cnn_in})."
                    )
                self.register_buffer("pattern_demand_context_channel_indices", context_idx, persistent=False)
                self.pattern_demand_context_size = 2  # basin-mean proxy current value and one-day delta
        else:
            self.register_buffer("pattern_demand_context_channel_indices", None, persistent=False)
            self.pattern_demand_context_size = 0
        pattern_demand_input_size += self.pattern_demand_context_size
        self.pattern_demand_query_proj = None
        if self.enable_hydro_connectivity_bias and self.attention_bias_type == "pattern":
            self.pattern_demand_query_proj = nn.Linear(pattern_demand_input_size, grid_hidden_size)

        # NLCD encoder. NLCD is per-cell land cover (annual, ~static within a year),
        # so a 1x1 conv (per-cell MLP) is the right encoder. The embedding feeds the
        # hydrologic connectivity bias only; it is not fused into the attention tokens.
        self.nlcd_encoder = None
        if self.nlcd_separate:
            self.nlcd_encoder = nn.Sequential(
                nn.Conv2d(self.nlcd_feature_dim, grid_hidden_size, kernel_size=1),
                nn.ReLU(),
            )

        self.last_qk_stats = None
        self.last_attn_stats = None

        # Residual hydrologic connectivity bias on the attention logits. Per-cell
        # context: soil moisture (dynamic, when soil_moisture_channel_idx is set),
        # z-scored elevation (DEM band 0), z-scored flow-path distance (DEM band 1),
        # and the NLCD embedding (when present).
        self.hydro_connectivity_bias = None
        self.pattern_attention_bias = None
        if self.enable_hydro_connectivity_bias:
            has_dem_supply_context = self.dem_feature_dim >= 2
            if self.dem_feature_dim == 1:
                raise ValueError(
                    "Attention bias DEM context requires either 0 bands or at least 2 bands "
                    "(elevation + flow-path distance)."
                )
            if self.attention_bias_type == "hydro_connectivity" and not has_dem_supply_context:
                raise ValueError("Hydrologic connectivity bias requires DEM with at least 2 bands.")
            if self.soil_moisture_channel_idx is not None and not (
                0 <= self.soil_moisture_channel_idx < self._cnn_in
            ):
                raise ValueError(
                    f"soil_moisture_channel_idx={self.soil_moisture_channel_idx} out of range "
                    f"[0, {self._cnn_in}) for the dynamic CONUS channels."
                )
            soil_dim = 1 if self.soil_moisture_channel_idx is not None else 0
            dem_dim = 2 if has_dem_supply_context else 0
            in_dim = soil_dim + dem_dim + (self.grid_hidden_size if self.nlcd_separate else 0)
            if in_dim == 0:
                raise ValueError("Attention bias requires at least one per-cell context feature.")
            if self.attention_bias_type == "hydro_connectivity":
                self.hydro_connectivity_bias = HydroConnectivityBias(
                    in_dim=in_dim,
                    hidden_dim=self.hydro_conn_hidden_dim,
                )
            else:
                self.pattern_attention_bias = PatternMediatedAttentionBias(
                    query_dim=self.grid_hidden_size,
                    supply_in_dim=in_dim,
                    hidden_dim=self.hydro_conn_hidden_dim,
                    pattern_dim=len(PATTERN_NAMES),
                    demand_temperature=self.pattern_demand_temperature,
                )
        self.last_hydro_bias = None
        self.last_hydro_bias_stats = None
        self.last_pattern_demand = None
        self.last_pattern_supply = None
        self.last_pattern_stats = None

        self.dropout_grid = nn.Dropout(dropout)
        if self.temporal_model == "lstm":
            self.lstm_cells = nn.ModuleList([
                nn.LSTMCell(
                    input_size=(basin_input_size + grid_hidden_size) if i == 0 else basin_hidden_size,
                    hidden_size=basin_hidden_size
                )
                for i in range(lstm_layers)
            ])
            self.dropout_lstm = nn.Dropout(dropout)
            self.output_layer = nn.Sequential(
                nn.Linear(basin_hidden_size, basin_hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(basin_hidden_size, output_size),
            )
        else:
            self.lstm_cells = None
            self.dropout_lstm = None
            self.output_layer = None
            self.mlp_head = nn.Sequential(
                nn.Linear(basin_input_size + grid_hidden_size, basin_hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(basin_hidden_size, basin_hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(basin_hidden_size, output_size),
            )

    def _select_grid_timestep(self, grid_features_seq, t, alpha_prior=None, theta_prior=None):
        if not self.nlcd_separate:
            if self.temporal_aggregator is None:
                return grid_features_seq[:, t, :, :, :]
            return self.temporal_aggregator.forward_step(
                grid_features_seq, t, alpha_prior=alpha_prior, theta_prior=theta_prior,
            )
        # FiLM: only CONUS channels go through gamma; NLCD (static within year) is read
        # at the current step and carried alongside for the encoder to split out.
        conus_seq = grid_features_seq[:, :, :self._cnn_in, :, :]
        nlcd_t = grid_features_seq[:, t, self._cnn_in:, :, :]
        if self.temporal_aggregator is None:
            conus_t = conus_seq[:, t, :, :, :]
        else:
            conus_t = self.temporal_aggregator.forward_step(
                conus_seq, t, alpha_prior=alpha_prior, theta_prior=theta_prior,
            )
        return torch.cat([conus_t, nlcd_t], dim=1)

    def _init_hidden(self, batch_size, device):
        """Initialize LSTM hidden states. Shapes: h,c = [layers, B, hidden]."""
        h_prev = torch.zeros(self.lstm_layers, batch_size, self.basin_hidden_size, device=device)
        c_prev = torch.zeros(self.lstm_layers, batch_size, self.basin_hidden_size, device=device)
        return h_prev, c_prev

    def _encode_grid(self, grid_features):
        """Encode the CONUS grid with the CNN. Shapes:
        grid_features: [B, C, H, W] -> grid_encoded: [B, N, HIDDEN]
        Only the CONUS channels are encoded; NLCD (when present) is excluded here and
        used solely in the hydrologic connectivity bias.
        """
        conus = grid_features[:, :self._cnn_in, :, :]
        grid_encoded_2d = self.grid_encoder(conus)  # [B, hidden, H, W]
        batch, out_ch, h, w = grid_encoded_2d.shape
        grid_encoded = grid_encoded_2d.permute(0, 2, 3, 1).reshape(batch, h * w, out_ch)
        return grid_encoded, h, w

    def _flatten_spatial(self, x):
        """Flatten spatial grid to tokens.
        x: [B, C, H, W] -> [B, N, C]
        """
        return x.permute(0, 2, 3, 1).reshape(x.size(0), -1, x.size(1))

    def _split_conus_dem(self, grid_features, dem_features):
        """Split CONUS and DEM inputs.
        Returns:
          conus: [B, C_conus, Hc, Wc]
          dem:   [B, C_dem,   Hd, Wd]
          conus_feature_dim: int
        """
        if dem_features is None:
            raise ValueError("dem_features is required (DEM is provided only as separate bias input).")
        conus = grid_features
        dem = torch.nan_to_num(dem_features, nan=0.0)
        conus_feature_dim = conus.size(1)
        return conus, dem, conus_feature_dim

    def _build_flowpath_theta_prior(self, grid_features_seq, grid_mask, dem_features, dem_to_conus):
        """
        Build a per-cell flowpath z-score prior from DEM band-2 flow-path distance.
        Larger flow distance -> larger z prior -> later lag tendency.
        Strict mode: mapped valid cells must have finite flow distance.
        Unmapped/out-of-mask cells remain neutral prior (0).
        Returns: [B, N] or None.
        """
        if self.temporal_aggregator is None:
            return None
        if self.scaled_gamma_dem_prior_mode != "flowpath":
            return None
        if dem_features is None:
            raise ValueError("DEM flowpath prior requested but dem_features is None.")
        if dem_features.size(1) < 2:
            raise ValueError(
                "DEM flowpath prior requires DEM band-2 (flow path distance). "
                f"Received dem_features with {dem_features.size(1)} channel(s)."
            )

        conus = grid_features_seq[:, 0, :, :, :]
        batch_size = conus.size(0)
        num_conus = conus.size(-2) * conus.size(-1)
        idx = self._build_dem_to_conus_index(
            dem=dem_features,
            conus=conus,
            dem_to_conus=dem_to_conus,
            device=conus.device,
            batch_size=batch_size,
        )
        flow = dem_features[:, 1, :, :].reshape(batch_size, -1)  # band-2 = flow path distance

        if idx.ndim == 1:
            idx = idx.reshape(1, -1)
        if idx.size(0) == 1 and batch_size > 1:
            idx_exp = idx.expand(batch_size, -1)
        elif idx.size(0) == batch_size:
            idx_exp = idx
        else:
            raise ValueError(
                f"DEM->CONUS index batch {idx.size(0)} does not match batch size {batch_size}."
            )
        if idx_exp.size(1) != flow.size(1):
            raise ValueError(
                f"DEM->CONUS index length {idx_exp.size(1)} does not match DEM flow tokens {flow.size(1)}."
            )

        mapped_dem = idx_exp >= 0
        idx_safe = idx_exp.clone()
        idx_safe[~mapped_dem] = 0
        if grid_mask is not None:
            if grid_mask.shape != (batch_size, num_conus):
                raise ValueError(
                    f"grid_mask shape {tuple(grid_mask.shape)} does not match {(batch_size, num_conus)}."
                )
            dem_mapped_to_valid_conus = mapped_dem & (grid_mask.gather(1, idx_safe) > 0)
        else:
            dem_mapped_to_valid_conus = mapped_dem
        bad_flow = dem_mapped_to_valid_conus & (~torch.isfinite(flow))
        if bad_flow.any():
            n_bad = int(bad_flow.sum().item())
            raise ValueError(
                f"Non-finite DEM flow-path values found for mapped valid cells: {n_bad} pixels. "
                "Fix upstream flow-distance generation/upsampling."
            )

        # Use only mapped DEM pixels that belong to valid CONUS cells.
        valid_dem = dem_mapped_to_valid_conus
        flow_safe = torch.where(valid_dem, flow, torch.zeros_like(flow))
        valid_f = valid_dem.to(dtype=flow_safe.dtype)

        sum_init = torch.zeros((batch_size, num_conus), device=flow_safe.device, dtype=flow_safe.dtype)
        sum_flow = sum_init.scatter_add(1, idx_safe, flow_safe * valid_f)
        cnt = sum_init.scatter_add(1, idx_safe, valid_f)
        mean_flow = torch.where(cnt > 0, sum_flow / cnt, torch.zeros_like(sum_flow))

        cell_valid = cnt > 0
        if grid_mask is not None:
            cell_valid = cell_valid & (grid_mask > 0)

        cell_valid_f = cell_valid.to(dtype=mean_flow.dtype)
        n_valid = cell_valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        basin_mean = (mean_flow * cell_valid_f).sum(dim=-1, keepdim=True) / n_valid
        var_num = ((mean_flow - basin_mean).pow(2) * cell_valid_f).sum(dim=-1, keepdim=True)
        basin_std = torch.sqrt(var_num / n_valid + 1e-6)
        flow_z = torch.where(cell_valid, (mean_flow - basin_mean) / basin_std, torch.zeros_like(mean_flow))

        flow_z = torch.where(cell_valid, flow_z, torch.zeros_like(flow_z))
        return flow_z

    def build_scaled_gamma_priors(self, grid_features_seq, grid_mask=None, dem_features=None, dem_to_conus=None):
        """
        Optional interface used by train/test diagnostics to match model-time gamma priors.
        Returns:
            alpha_prior: [B, N] or None
            theta_prior: [B, N] or None
        """
        flow_z = self._build_flowpath_theta_prior(
            grid_features_seq=grid_features_seq,
            grid_mask=grid_mask,
            dem_features=dem_features,
            dem_to_conus=dem_to_conus,
        )
        if flow_z is None:
            return None, None

        alpha_prior = flow_z
        theta_prior = flow_z
        if self.scaled_gamma_alpha_prior_scale is not None:
            alpha_prior = alpha_prior * self.scaled_gamma_alpha_prior_scale
        if self.scaled_gamma_theta_prior_scale is not None:
            theta_prior = theta_prior * self.scaled_gamma_theta_prior_scale
        return alpha_prior, theta_prior

    def _build_dem_to_conus_index(self, dem, conus, dem_to_conus, device, batch_size):
        """Build same-grid DEM->CONUS index mapping."""
        dem_h, dem_w = dem.shape[-2:]
        num_dem = dem_h * dem_w

        if dem_to_conus is not None:
            idx = dem_to_conus.to(device=device)
            # Same-grid dataset mapping is expected as [H_dem, W_dem] or [B, H_dem, W_dem].
            if idx.ndim == 3:
                idx = idx.reshape(idx.size(0), -1)  # [B, N_dem]
            elif idx.ndim == 2:
                if idx.shape != (dem_h, dem_w):
                    raise ValueError(
                        f"Expected dem_to_conus shape {(dem_h, dem_w)}, got {tuple(idx.shape)}."
                    )
                idx = idx.reshape(1, -1)
            else:
                raise ValueError(
                    f"Expected dem_to_conus ndim 2 or 3, got ndim={idx.ndim}."
                )
            if idx.size(1) != num_dem:
                raise ValueError(
                    f"DEM->CONUS map size {idx.size(1)} does not match DEM grid {dem_h}x{dem_w}."
                )
        else:
            # Fallback identity map for same-grid DEM/CONUS.
            if dem.shape[-2:] != conus.shape[-2:]:
                raise ValueError(
                    f"DEM grid {tuple(dem.shape[-2:])} must match CONUS grid {tuple(conus.shape[-2:])}."
                )
            idx = torch.arange(num_dem, device=device, dtype=torch.int64).reshape(1, -1)
        return idx

    def _static_dem_band_z_bias(self, dem_flat, idx, num_conus, band_idx):
        """Build per-cell static DEM z-bias map from a single DEM band.
        dem_flat: [B, N_dem, C_dem], idx: [B, N_dem] or [1, N_dem] -> [B, N_conus]
        """
        if dem_flat.size(-1) <= band_idx:
            raise ValueError(
                f"Requested DEM band {band_idx} but dem_feature_dim={dem_flat.size(-1)}."
            )
        band = dem_flat[:, :, band_idx]
        batch, num_dem = band.shape

        if idx.ndim == 1:
            idx = idx.reshape(1, -1)
        if idx.size(1) != num_dem:
            raise ValueError(
                f"DEM->CONUS index length {idx.size(1)} does not match DEM tokens {num_dem}."
            )
        if idx.size(0) == 1 and batch > 1:
            idx_exp = idx.expand(batch, -1)
        elif idx.size(0) == batch:
            idx_exp = idx
        else:
            raise ValueError(
                f"DEM->CONUS index batch {idx.size(0)} does not match batch size {batch}."
            )

        valid = idx_exp >= 0
        idx_safe = idx_exp.clone()
        idx_safe[~valid] = 0
        valid_f = valid.to(band.dtype)

        sum_init = torch.zeros((batch, num_conus), device=band.device, dtype=band.dtype)
        sum_band = sum_init.scatter_add(1, idx_safe, band * valid_f)
        cnt = sum_init.scatter_add(1, idx_safe, valid_f)
        mean_band = torch.where(cnt > 0, sum_band / cnt, torch.zeros_like(sum_band))

        cell_valid = cnt > 0
        cell_valid_f = cell_valid.to(mean_band.dtype)
        n_valid = cell_valid_f.sum(dim=-1, keepdim=True)
        basin_band_mean = torch.where(
            n_valid > 0,
            (mean_band * cell_valid_f).sum(dim=-1, keepdim=True) / n_valid,
            torch.zeros_like(n_valid),
        )
        var_num = ((mean_band - basin_band_mean).pow(2) * cell_valid_f).sum(dim=-1, keepdim=True)
        basin_var = torch.where(n_valid > 0, var_num / n_valid, torch.ones_like(n_valid))
        basin_std = torch.sqrt(basin_var + 1e-6)

        z = torch.where(cell_valid, (mean_band - basin_band_mean) / basin_std, torch.zeros_like(mean_band))
        return z

    def _build_bias_aux_features(self, grid_features, dem_flat, idx, num_conus):
        """Build per-cell auxiliary context shared by attention-bias modules."""
        feat_parts = []
        if self.soil_moisture_channel_idx is not None:
            sm = grid_features[:, self.soil_moisture_channel_idx:self.soil_moisture_channel_idx + 1, :, :]
            feat_parts.append(self._flatten_spatial(sm))  # soil moisture, [B, N, 1]
        if self.dem_feature_dim >= 2:
            if dem_flat is None or idx is None:
                raise ValueError("DEM supply context is configured but DEM inputs are missing.")
            elev_z = self._static_dem_band_z_bias(dem_flat, idx, num_conus=num_conus, band_idx=0)
            flow_z = self._static_dem_band_z_bias(dem_flat, idx, num_conus=num_conus, band_idx=1)
            feat_parts += [elev_z.unsqueeze(-1), flow_z.unsqueeze(-1)]  # each [B, N, 1]
        if self.nlcd_separate:
            nlcd = grid_features[:, self._cnn_in:, :, :]
            nlcd_emb = self.nlcd_encoder(nlcd)  # [B, hidden, H, W]
            feat_parts.append(self._flatten_spatial(nlcd_emb))  # [B, N, hidden]
        return torch.cat(feat_parts, dim=-1)

    def _build_hydro_connectivity_bias(self, grid_features, dem_flat, idx, num_conus, grid_mask):
        """Residual hydrologic connectivity bias per CONUS cell.

        Per-cell context: soil moisture (dynamic, when soil_moisture_channel_idx is
        set), z-scored elevation (DEM band 0), z-scored flow-path distance (DEM band 1),
        and the NLCD embedding (when present). Returns a tanh-bounded additive bias
        [B, N_conus].
        """
        feats = self._build_bias_aux_features(grid_features, dem_flat, idx, num_conus)

        bias = self.hydro_connectivity_bias(feats)  # [B, N]
        if grid_mask is not None:
            bias = bias * (grid_mask > 0).to(bias.dtype)
        return bias

    def _build_pattern_attention_bias(
        self,
        demand_query,
        grid_features,
        dem_flat,
        idx,
        num_conus,
        grid_mask,
    ):
        """Pattern-mediated query-cell compatibility bias.

        Demand is computed from a basin demand token through separate layers.
        Supply is computed from the auxiliary hydrologic/terrain/land-cover
        context alone.
        """
        supply_features = self._build_bias_aux_features(grid_features, dem_flat, idx, num_conus)
        bias, demand, supply = self.pattern_attention_bias(demand_query, supply_features)
        if grid_mask is not None:
            bias = bias * (grid_mask > 0).to(bias.dtype)
        return bias, demand, supply

    def _basin_mean_proxy(self, grid_features, grid_mask):
        """Basin-mean dynamic proxy used as extra pattern-demand context."""
        if self.pattern_demand_context_channel_indices is None:
            return None
        idx = self.pattern_demand_context_channel_indices.to(device=grid_features.device)
        proxy_grid = grid_features.index_select(1, idx).sum(dim=1)  # [B, H, W]
        proxy_flat = proxy_grid.reshape(proxy_grid.size(0), -1)
        if grid_mask is None:
            return proxy_flat.mean(dim=1, keepdim=True)
        valid = (grid_mask > 0).to(dtype=proxy_flat.dtype, device=proxy_flat.device)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (proxy_flat * valid).sum(dim=1, keepdim=True) / denom

    def _build_pattern_demand_context(self, grid_features, grid_mask, prev_grid_features=None):
        """Return [B, 2] with proxy current value and one-step delta, or None."""
        current = self._basin_mean_proxy(grid_features, grid_mask)
        if current is None:
            return None
        if prev_grid_features is None:
            delta = torch.zeros_like(current)
        else:
            previous = self._basin_mean_proxy(prev_grid_features, grid_mask)
            delta = current - previous
        return torch.cat([current, delta], dim=-1)

    def _summarize_pattern(self, demand, supply, grid_mask):
        """Summarize demand/supply activations for lightweight training logs."""
        with torch.no_grad():
            demand_mean = demand.reshape(-1, demand.size(-1)).mean(dim=0)
            if grid_mask is not None:
                valid = grid_mask > 0
                if valid.any():
                    supply_vals = supply[valid]
                else:
                    return None
            else:
                supply_vals = supply.reshape(-1, supply.size(-1))
            if supply_vals.numel() == 0:
                return None
            supply_mean = supply_vals.mean(dim=0)
            stats = {}
            for pattern_idx, pattern_name in enumerate(PATTERN_NAMES):
                stats[f"demand_{pattern_name}"] = float(demand_mean[pattern_idx].item())
                stats[f"supply_{pattern_name}"] = float(supply_mean[pattern_idx].item())
            return stats

    def _summarize_bias(self, bias, grid_mask):
        """Compute summary stats (mean/std/min/max over valid CONUS cells) for logging."""
        with torch.no_grad():
            if grid_mask is not None:
                valid = grid_mask > 0
                if valid.any():
                    bias_vals = bias[valid]
                else:
                    return None
            else:
                bias_vals = bias.reshape(-1)
            if bias_vals.numel() == 0:
                return None
            return {
                "mean": bias_vals.mean().item(),
                "std": bias_vals.std(unbiased=False).item(),
                "min": bias_vals.min().item(),
                "max": bias_vals.max().item(),
            }

    def _summarize_qk_logits(self, qk_logits, grid_mask):
        """Compute summary stats for pre-attention QK logits (proxy)."""
        with torch.no_grad():
            if grid_mask is not None:
                valid = grid_mask > 0
                if valid.any():
                    vals = qk_logits[valid]
                else:
                    return None
            else:
                vals = qk_logits.reshape(-1)
            if vals.numel() == 0:
                return None
            return {
                "mean": vals.mean().item(),
                "std": vals.std(unbiased=False).item(),
                "min": vals.min().item(),
                "max": vals.max().item(),
            }

    def _build_attn_mask(self, dem_bias, num_heads, dtype):
        """Expand bias to attention mask shape. [B, N] -> [B*H, 1, N]."""
        if dem_bias is None:
            return None
        attn_mask = dem_bias.unsqueeze(1)  # [B, 1, N_conus]
        if num_heads > 1:
            attn_mask = attn_mask.repeat_interleave(num_heads, dim=0)
        return attn_mask.to(dtype=dtype)

    def forward(self, basin_features, grid_features, grid_mask=None, dem_features=None,
                dem_to_conus=None, h_prev=None, c_prev=None, return_attention=False,
                return_nobias=False, pattern_demand_context=None):
        """
        Args:
            basin_features: [batch, basin_input_size] or [batch, 1, basin_input_size]
            grid_features: [batch, channels, H, W]
            grid_mask: [batch, num_grids] with 1 for valid cells, 0 for padded
            dem_features: [batch, dem_channels, H_dem, W_dem] (separate DEM bias input)
            dem_to_conus: optional [H_dem, W_dem] mapping of DEM pixels to CONUS cells
        Returns:
            output: [batch, output_size]
            h_new, c_new: [batch, basin_hidden_size]
            attention_weights (optional): [batch, 1, num_grids]
        """
        if basin_features.dim() == 3:
            # [B, 1, F] -> [B, F]
            basin_features = basin_features.squeeze(1)
        batch_size = basin_features.size(0)

        if self.temporal_model == "lstm":
            if h_prev is None or c_prev is None:
                h_prev, c_prev = self._init_hidden(batch_size, basin_features.device)
            if h_prev.dim() == 2:
                h_prev = h_prev.unsqueeze(0)
            if c_prev.dim() == 2:
                c_prev = c_prev.unsqueeze(0)

        # Encode CONUS grid: [B, C, H, W] -> [B, N, hidden]
        grid_encoded, h, w = self._encode_grid(grid_features)

        # Basin query for spatial attention: [B, 1, grid_hidden]
        # Optionally restrict the query to a subset of basin features (daily drivers).
        if self.query_feature_indices is None:
            query_input = basin_features
        else:
            query_input = basin_features.index_select(-1, self.query_feature_indices)
        query = self.query_proj(query_input).unsqueeze(1)

        # Spatial keys/values from CONUS grid: [B, N_conus, grid_hidden]
        key = grid_encoded
        value = grid_encoded

        # Proxy QK logits before MultiheadAttention projections (for scale debugging).
        qk_logits = torch.matmul(query, key.transpose(1, 2)).squeeze(1)
        qk_logits = qk_logits / math.sqrt(key.size(-1))
        self.last_qk_stats = self._summarize_qk_logits(qk_logits, grid_mask)

        key_padding_mask = None
        if grid_mask is not None:
            key_padding_mask = (grid_mask == 0)  # True = ignore

        attn_mask = None
        self.last_hydro_bias = None
        self.last_attn_stats = None
        self.last_pattern_demand = None
        self.last_pattern_supply = None
        self.last_pattern_stats = None
        if self.enable_hydro_connectivity_bias:
            conus = grid_features
            conus_flat = self._flatten_spatial(conus)  # [B, N_conus, C_conus]
            dem_flat = None
            idx = None
            if self.dem_feature_dim >= 2:
                conus, dem, _ = self._split_conus_dem(grid_features, dem_features)
                conus_flat = self._flatten_spatial(conus)
                dem_flat = self._flatten_spatial(dem)
                idx = self._build_dem_to_conus_index(
                    dem, conus, dem_to_conus, conus_flat.device, batch_size
                )
            if self.attention_bias_type == "pattern":
                # Separate basin token for pattern demand. This can use all basin
                # features even when the QK attention query is intentionally restricted.
                if self.pattern_demand_feature_indices is None:
                    pattern_demand_input = basin_features
                else:
                    pattern_demand_input = basin_features.index_select(-1, self.pattern_demand_feature_indices)
                if self.pattern_demand_context_size > 0:
                    if pattern_demand_context is None:
                        pattern_demand_context = self._build_pattern_demand_context(
                            grid_features,
                            grid_mask,
                            prev_grid_features=None,
                        )
                    if pattern_demand_context is None:
                        raise ValueError("pattern demand context is enabled but could not be built.")
                    pattern_demand_context = pattern_demand_context.to(
                        device=pattern_demand_input.device,
                        dtype=pattern_demand_input.dtype,
                    )
                    if pattern_demand_context.shape != (
                        pattern_demand_input.size(0),
                        self.pattern_demand_context_size,
                    ):
                        raise ValueError(
                            f"pattern_demand_context shape {tuple(pattern_demand_context.shape)} does not match "
                            f"{(pattern_demand_input.size(0), self.pattern_demand_context_size)}."
                        )
                    pattern_demand_input = torch.cat([pattern_demand_input, pattern_demand_context], dim=-1)
                pattern_demand_query = self.pattern_demand_query_proj(pattern_demand_input).unsqueeze(1)
                hydro_bias, demand, supply = self._build_pattern_attention_bias(
                    pattern_demand_query,
                    grid_features,
                    dem_flat,
                    idx,
                    conus_flat.size(1),
                    grid_mask,
                )
                self.last_pattern_demand = demand
                self.last_pattern_supply = supply
                self.last_pattern_stats = self._summarize_pattern(demand, supply, grid_mask)
            else:
                hydro_bias = self._build_hydro_connectivity_bias(
                    grid_features, dem_flat, idx, conus_flat.size(1), grid_mask
                )
            self.last_hydro_bias = hydro_bias
            self.last_hydro_bias_stats = self._summarize_bias(hydro_bias, grid_mask)
            attn_mask = self._build_attn_mask(hydro_bias, self.cross_attention.num_heads, query.dtype)

        # Use additive float mask when the bias mask is additive float, to avoid dtype mismatch.
        if attn_mask is not None and key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(dtype=query.dtype)
            key_padding_mask = key_padding_mask.masked_fill(key_padding_mask > 0, float("-inf"))

        use_pattern_mix = (
            attn_mask is not None
            and self.attention_bias_type == "pattern"
            and self.pattern_attention_mix_alpha > 0
        )
        if use_pattern_mix:
            learned_attended, learned_weights = self.cross_attention(
                query, key, value,
                key_padding_mask=key_padding_mask,
                attn_mask=None,
                need_weights=return_attention,
                average_attn_weights=True,
            )
            pattern_attended, pattern_weights = self.cross_attention(
                torch.zeros_like(query),
                torch.zeros_like(key),
                value,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                need_weights=return_attention,
                average_attn_weights=True,
            )
            alpha = self.pattern_attention_mix_alpha
            attended = (1.0 - alpha) * learned_attended + alpha * pattern_attended
            if return_attention:
                attn_weights = (1.0 - alpha) * learned_weights + alpha * pattern_weights
            else:
                attn_weights = None
            attn_weights_nobias = learned_weights if return_attention and return_nobias else None
        else:
            # Legacy path: add the hydrologic bias directly to learned attention logits.
            attended, attn_weights = self.cross_attention(
                query, key, value,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                need_weights=return_attention,
                average_attn_weights=True,
            )
            attn_weights_nobias = None
            if return_attention and return_nobias and attn_mask is not None:
                _, attn_weights_nobias = self.cross_attention(
                    query, key, value,
                    key_padding_mask=key_padding_mask,
                    attn_mask=None,
                    need_weights=True,
                    average_attn_weights=True,
                )
        if return_attention and attn_weights is not None:
            # attn_weights: [B, 1, N_conus]
            with torch.no_grad():
                attn_vals = attn_weights.squeeze(1)
                max_vals = attn_vals.max(dim=-1).values
                self.last_attn_stats = {
                    "max": float(max_vals.max().item()),
                    "mean_max": float(max_vals.mean().item()),
                }

        attended = attended.squeeze(1)  # [B, grid_hidden]
        attended = self.dropout_grid(attended)

        # Combine basin features with attended CONUS context: [B, basin_dim + grid_hidden]
        combined_input = torch.cat([basin_features, attended], dim=-1)
        if self.temporal_model == "lstm":
            h_list = []
            c_list = []
            layer_input = combined_input
            for layer_idx, cell in enumerate(self.lstm_cells):
                h_i, c_i = cell(layer_input, (h_prev[layer_idx], c_prev[layer_idx]))
                h_list.append(h_i)
                c_list.append(c_i)
                layer_input = h_i

            h_new = torch.stack(h_list, dim=0)
            c_new = torch.stack(c_list, dim=0)
            h_top = self.dropout_lstm(h_new[-1])
            output = self.output_layer(h_top)
        else:
            output = self.mlp_head(combined_input)
            h_new = h_prev
            c_new = c_prev

        if return_attention:
            if return_nobias:
                return output, h_new, c_new, attn_weights, attn_weights_nobias
            return output, h_new, c_new, attn_weights
        if self.temporal_model == "lstm" and self.lstm_layers == 1:
            return output, h_new[0], c_new[0]
        return output, h_new, c_new

    def predict_sequence(self, basin_features_seq, grid_features_seq, grid_mask=None,
                         dem_features=None, dem_to_conus=None, return_pattern_demand=False):
        if basin_features_seq.dim() == 4:
            basin_features_seq = basin_features_seq.squeeze(2)

        batch_size, seq_len, _ = basin_features_seq.shape
        spatial_offset = grid_features_seq.size(1) - seq_len
        h = None
        c = None
        preds = []
        pattern_demand_list = []
        gamma_alpha_prior, gamma_theta_prior = self.build_scaled_gamma_priors(
            grid_features_seq=grid_features_seq,
            grid_mask=grid_mask,
            dem_features=dem_features,
            dem_to_conus=dem_to_conus,
        )
        for t in range(seq_len):
            # Step through time: basin_t [B, F], grid_t [B, C, H, W]
            basin_t = basin_features_seq[:, t, :]
            spatial_t = t + spatial_offset
            grid_t = self._select_grid_timestep(
                grid_features_seq,
                spatial_t,
                alpha_prior=gamma_alpha_prior,
                theta_prior=gamma_theta_prior,
            )
            pattern_demand_context = None
            if self.pattern_demand_context_size > 0:
                raw_grid_t = grid_features_seq[:, spatial_t, :, :, :]
                raw_prev_grid_t = grid_features_seq[:, spatial_t - 1, :, :, :] if spatial_t > 0 else None
                pattern_demand_context = self._build_pattern_demand_context(
                    raw_grid_t,
                    grid_mask,
                    prev_grid_features=raw_prev_grid_t,
                )
            pred_t, h, c = self.forward(
                basin_t, grid_t, grid_mask, dem_features, dem_to_conus, h, c,
                pattern_demand_context=pattern_demand_context,
            )
            preds.append(pred_t)
            if return_pattern_demand:
                if self.attention_bias_type != "pattern":
                    raise ValueError("pattern demand requested but attention_bias_type is not 'pattern'.")
                if self.last_pattern_demand is None:
                    raise ValueError("pattern demand requested but last_pattern_demand is missing.")
                pattern_demand_list.append(self.last_pattern_demand.squeeze(1))

        predictions = torch.stack(preds, dim=1)  # [B, seq_len, output_size]
        if return_pattern_demand:
            pattern_demand = torch.stack(pattern_demand_list, dim=1)  # [B, seq_len, P]
            return predictions, pattern_demand
        return predictions

    def predict_sequence_with_attention(self, basin_features_seq, grid_features_seq, grid_mask=None,
                                        dem_features=None, dem_to_conus=None, return_bias=False,
                                        return_nobias=False, return_patterns=False):
        if basin_features_seq.dim() == 4:
            basin_features_seq = basin_features_seq.squeeze(2)

        batch_size, seq_len, _ = basin_features_seq.shape
        spatial_offset = grid_features_seq.size(1) - seq_len
        h = None
        c = None
        preds = []
        attn_list = []
        attn_nobias_list = []
        bias_list = []
        pattern_demand_list = []
        pattern_supply_list = []
        gamma_alpha_prior, gamma_theta_prior = self.build_scaled_gamma_priors(
            grid_features_seq=grid_features_seq,
            grid_mask=grid_mask,
            dem_features=dem_features,
            dem_to_conus=dem_to_conus,
        )
        for t in range(seq_len):
            # Step through time with attention outputs.
            basin_t = basin_features_seq[:, t, :]
            spatial_t = t + spatial_offset
            grid_t = self._select_grid_timestep(
                grid_features_seq,
                spatial_t,
                alpha_prior=gamma_alpha_prior,
                theta_prior=gamma_theta_prior,
            )
            pattern_demand_context = None
            if self.pattern_demand_context_size > 0:
                raw_grid_t = grid_features_seq[:, spatial_t, :, :, :]
                raw_prev_grid_t = grid_features_seq[:, spatial_t - 1, :, :, :] if spatial_t > 0 else None
                pattern_demand_context = self._build_pattern_demand_context(
                    raw_grid_t,
                    grid_mask,
                    prev_grid_features=raw_prev_grid_t,
                )
            if return_nobias:
                pred_t, h, c, attn, attn_nobias = self.forward(
                    basin_t, grid_t, grid_mask, dem_features, dem_to_conus, h, c,
                    return_attention=True, return_nobias=True,
                    pattern_demand_context=pattern_demand_context,
                )
                attn_nobias_list.append(attn_nobias.squeeze(1) if attn_nobias is not None else attn.squeeze(1))
            else:
                pred_t, h, c, attn = self.forward(
                    basin_t, grid_t, grid_mask, dem_features, dem_to_conus, h, c,
                    return_attention=True,
                    pattern_demand_context=pattern_demand_context,
                )
            preds.append(pred_t)
            attn_list.append(attn.squeeze(1))
            if return_bias:
                if self.last_hydro_bias is None:
                    raise ValueError("bias requested but last_hydro_bias is None (enable_hydro_connectivity_bias?).")
                bias_list.append(self.last_hydro_bias.detach())
            if return_patterns:
                if self.attention_bias_type != "pattern":
                    raise ValueError("pattern export requested but attention_bias_type is not 'pattern'.")
                if self.last_pattern_demand is None or self.last_pattern_supply is None:
                    raise ValueError("pattern export requested but pattern demand/supply is missing.")
                pattern_demand_list.append(self.last_pattern_demand.squeeze(1).detach())  # [B, P]
                pattern_supply_list.append(self.last_pattern_supply.detach())             # [B, N, P]

        predictions = torch.stack(preds, dim=1)  # [B, seq_len, output_size]
        attention = torch.stack(attn_list, dim=1)  # [B, seq_len, N_conus]
        if return_nobias:
            attention_nobias = torch.stack(attn_nobias_list, dim=1)  # [B, seq_len, N_conus]
        if return_patterns:
            pattern_demand = torch.stack(pattern_demand_list, dim=1)  # [B, seq_len, P]
            pattern_supply = torch.stack(pattern_supply_list, dim=1)  # [B, seq_len, N_conus, P]
        if return_bias:
            bias = torch.stack(bias_list, dim=1)  # [B, seq_len, N_conus]
            if return_nobias and return_patterns:
                return predictions, attention, bias, attention_nobias, pattern_demand, pattern_supply
            if return_nobias:
                return predictions, attention, bias, attention_nobias
            if return_patterns:
                return predictions, attention, bias, pattern_demand, pattern_supply
            return predictions, attention, bias
        if return_nobias and return_patterns:
            return predictions, attention, attention_nobias, pattern_demand, pattern_supply
        if return_nobias:
            return predictions, attention, attention_nobias
        if return_patterns:
            return predictions, attention, pattern_demand, pattern_supply
        return predictions, attention


class _UNetConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)


class _UNetGridEncoder(nn.Module):
    """3-level U-Net encoder used as a drop-in spatial backbone."""

    def __init__(self, in_channels, base_channels=32, out_channels=128):
        super().__init__()
        self.enc1 = _UNetConvBlock(in_channels, base_channels)
        self.enc2 = _UNetConvBlock(base_channels, base_channels * 2)
        self.enc3 = _UNetConvBlock(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1)
        self.up1 = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)
        self.out_proj = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(x) + x2
        x = F.interpolate(x, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(x) + x1
        return self.out_proj(x)


class BasinMultiModalUNet_BasinQuery(BasinMultiModalLSTM_BasinQuery):
    """Basin-query model with U-Net as the spatial encoder backbone."""

    def __init__(self, *args, unet_base_channels=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.grid_encoder = _UNetGridEncoder(
            in_channels=self._cnn_in,
            base_channels=unet_base_channels,
            out_channels=self.grid_hidden_size,
        )


class SalinityLSTM(nn.Module):
    """
    LSTM model for salinity prediction (basin-only baseline; no spatial inputs).
    """
    uses_spatial = False

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 254,
        num_layers: int = 3,
        dropout: float = 0.0,
        mlp_dim: int = 512,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.mlp_dim = mlp_dim
        self.output_size = 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.relu = nn.ReLU()
        self.mlp_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear1 = nn.Linear(hidden_size, self.mlp_dim)
        self.linear2 = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.hidden2out = nn.Linear(self.mlp_dim, self.output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        output = self.mlp_dropout(self.relu(self.linear1(output)))
        output = self.mlp_dropout(self.relu(self.linear2(output)))
        output = self.hidden2out(output)
        return output.squeeze(-1)

    def predict_sequence(self, basin_features_seq, grid_features_seq=None, grid_mask=None):
        """Unified prediction interface matching multi-modal models. Spatial args are ignored."""
        if basin_features_seq.dim() == 4:
            basin_features_seq = basin_features_seq.squeeze(2)
        return self.forward(basin_features_seq).unsqueeze(-1)  # [B, T, 1]
