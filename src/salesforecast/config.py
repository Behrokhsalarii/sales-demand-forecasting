"""Configuration for the sales forecasting pipeline.

The YAML file in ``config/config.yaml`` is the single place where origins,
horizon, model hyperparameters and business-cost assumptions live.  Code
never hard-codes a date or a cost; if you change the YAML you change the
experiment, and the change is visible in git diff.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_ORIGINS = ("2015-04-18", "2015-05-30", "2015-06-19")


@dataclass
class InventoryConfig:
    """Illustrative replenishment assumptions (see docs/MODEL_CARD.md)."""

    lead_time_days: int = 3
    review_period_days: int = 7
    # Costs are expressed per euro of daily demand ("sales units"), because
    # the Rossmann data contain revenue, not units, prices or margins.
    holding_cost_per_unit_day: float = 0.002
    stockout_costs_per_unit: tuple[float, ...] = (0.15, 0.30, 0.60)


@dataclass
class Config:
    seed: int = 42
    horizon_days: int = 42
    # Rolling-origin cutoffs: train on data <= cutoff, forecast the next
    # 42 calendar days.  The last origin is the final 42 days of train.csv.
    origins: tuple[str, ...] = DEFAULT_ORIGINS
    # Direct-scheme origins are sampled every `origin_step_days` days.
    # For early stopping, origins in the last `stop_origin_window_days`
    # before (cutoff - horizon) form the stop set; their targets never
    # cross the evaluation origin (see train.py docstring).
    origin_step_days: int = 28
    stop_origin_window_days: int = 42
    min_origin_offset_days: int = 120  # first origin needs some history
    quantile_levels: tuple[float, float] = (0.10, 0.90)
    lightgbm: dict = field(
        default_factory=lambda: {
            "objective": "regression",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "min_child_samples": 40,
            "subsample": 0.9,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "n_jobs": 2,
            "random_state": 42,
            "verbosity": -1,
        }
    )
    xgboost_max_rounds: int = 1000  # comparison model runs a smaller budget
    xgboost: dict = field(
        default_factory=lambda: {
            "objective": "reg:squarederror",
            "max_depth": 7,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "max_bin": 128,
            "enable_categorical": True,
            "n_jobs": 2,
            "random_state": 42,
        }
    )
    max_rounds: int = 1500
    early_stopping_rounds: int = 100
    # Small, documented search evaluated on the first origin's pre-origin
    # tail only (never on a validation block). See train.run_tuning.
    tuning_candidates: tuple[dict, ...] = (
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40},
        {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 40},
        {"num_leaves": 127, "learning_rate": 0.03, "min_child_samples": 40},
        {"num_leaves": 63, "learning_rate": 0.08, "min_child_samples": 20},
        {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 100},
        {"num_leaves": 31, "learning_rate": 0.08, "min_child_samples": 20},
    )
    inventory: InventoryConfig = field(default_factory=InventoryConfig)


def _inventory_from_dict(data: dict) -> InventoryConfig:
    base = InventoryConfig()
    return InventoryConfig(
        lead_time_days=int(data.get("lead_time_days", base.lead_time_days)),
        review_period_days=int(data.get("review_period_days", base.review_period_days)),
        holding_cost_per_unit_day=float(data.get("holding_cost_per_unit_day", base.holding_cost_per_unit_day)),
        stockout_costs_per_unit=tuple(
            float(c) for c in data.get("stockout_costs_per_unit", base.stockout_costs_per_unit)
        ),
    )


def load_config(path: str | Path | None = None) -> Config:
    """Load config from YAML, falling back to the dataclass defaults."""
    cfg = Config()
    if path is None:
        return cfg
    p = Path(path)
    if not p.exists():
        return cfg
    raw = yaml.safe_load(p.read_text()) or {}
    if "seed" in raw:
        cfg.seed = int(raw["seed"])
    if "horizon_days" in raw:
        cfg.horizon_days = int(raw["horizon_days"])
    if "origins" in raw:
        cfg.origins = tuple(str(o) for o in raw["origins"])
    if "origin_step_days" in raw:
        cfg.origin_step_days = int(raw["origin_step_days"])
    if "stop_origin_window_days" in raw:
        cfg.stop_origin_window_days = int(raw["stop_origin_window_days"])
    if "min_origin_offset_days" in raw:
        cfg.min_origin_offset_days = int(raw["min_origin_offset_days"])
    if "quantile_levels" in raw:
        cfg.quantile_levels = tuple(float(q) for q in raw["quantile_levels"])
    if "lightgbm" in raw:
        cfg.lightgbm.update(raw["lightgbm"])
    if "xgboost" in raw:
        cfg.xgboost.update(raw["xgboost"])
    if "max_rounds" in raw:
        cfg.max_rounds = int(raw["max_rounds"])
    if "xgboost_max_rounds" in raw:
        cfg.xgboost_max_rounds = int(raw["xgboost_max_rounds"])
    if "early_stopping_rounds" in raw:
        cfg.early_stopping_rounds = int(raw["early_stopping_rounds"])
    if "tuning_candidates" in raw:
        cfg.tuning_candidates = tuple(dict(c) for c in raw["tuning_candidates"])
    if "inventory" in raw:
        cfg.inventory = _inventory_from_dict(raw["inventory"])
    # Keep model seeds in lock-step with the global seed.
    cfg.lightgbm["random_state"] = cfg.seed
    cfg.xgboost["random_state"] = cfg.seed
    return cfg
