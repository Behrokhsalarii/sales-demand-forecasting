"""Leakage invariance: future sales must not change origin-frozen features."""

import numpy as np
import pandas as pd
from conftest import make_mini_cfg

from salesforecast.config import Config
from salesforecast.features import FEATURE_COLUMNS, SalesHistory, build_direct_features
from salesforecast.train import build_pooled, origin_grid, split_origins


def test_future_perturbation_invariance(tiny_panel):
    panel = tiny_panel
    T = 40  # origin day index
    lo = panel.global_start + pd.Timedelta(days=T)
    rows = panel.train[(panel.train["Date"] > lo) & (panel.train["Date"] <= lo + pd.Timedelta(days=7))].reset_index(
        drop=True
    )
    f1 = build_direct_features(rows, panel.prep, panel.history, T)

    poisoned = panel.history.sales.copy()
    poisoned[:, T + 1 :] += 999_999  # rewrite the entire future
    hist2 = SalesHistory(poisoned, panel.history.open_mask, panel.history.global_start)
    f2 = build_direct_features(rows, panel.prep, hist2, T)

    assert np.abs(f1.to_numpy(np.float64) - f2.to_numpy(np.float64)).max() == 0.0


def test_pooled_targets_never_cross_cutoff(tiny_panel):
    panel = tiny_panel
    cfg = make_mini_cfg()
    cutoff_idx = 63
    origins = origin_grid(cutoff_idx - cfg.horizon_days, cfg)
    fit_o, stop_o = split_origins(origins, cutoff_idx, cfg)
    _, y_fit = build_pooled(panel, fit_o, cfg)
    _, y_stop = build_pooled(panel, stop_o, cfg)
    cutoff_date = panel.global_start + pd.Timedelta(days=cutoff_idx)
    assert pd.to_datetime(y_fit["Date"]).max() < cutoff_date
    assert pd.to_datetime(y_stop["Date"]).max() <= cutoff_date


def test_customers_is_never_a_feature():
    assert "Customers" not in FEATURE_COLUMNS


def test_origin_split_uses_config_window(tiny_panel):
    cfg = Config(horizon_days=42, origin_step_days=21, stop_origin_window_days=42, min_origin_offset_days=120)
    origins = origin_grid(800, cfg)
    fit_o, stop_o = split_origins(origins, 842, cfg)
    assert all(t <= 842 - 42 - 42 for t in fit_o)
    assert stop_o and all(842 - 42 - 42 < t <= 842 - 42 for t in stop_o)
