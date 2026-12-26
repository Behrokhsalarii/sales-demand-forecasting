"""Metrics and naive baselines.

RMSPE is the primary metric (the Rossmann competition definition: rows
with zero sales are excluded, error is relative to the actual).  RMSE/MAE
in currency units and signed bias are reported alongside so a reader can
tell whether a model is merely good at percentages or also unbiased in
money terms.  Baselines are computed under the *identical* rolling-origin
protocol as the boosted models, frozen at each origin -- a model that
cannot beat "same weekday last month" on every fold has no value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import SalesHistory, StorePrep

# Static-only features (known at the origin): the ridge baseline must not
# peek at within-horizon actuals, so no history features are allowed here.
RIDGE_FEATURES = [
    "Year",
    "Month",
    "DayOfWeek",
    "WeekOfYear",
    "IsWeekend",
    "Promo",
    "SchoolHoliday",
    "IsPromo2Month",
    "CompetitionDistance",
    "CompetitionDistanceMissing",
    "CompetitionOpenMonths",
    "CompetitionUnknown",
    "Promo2Active",
    "Promo2OpenWeeks",
    "HorizonDay",
]


def rmspe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    mask = y > 0
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean(((y[mask] - p[mask]) / y[mask]) ** 2)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y - p)))


def bias_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed percentage error over rows with y > 0 (forecast minus actual)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    mask = y > 0
    if not mask.any():
        return float("nan")
    return float(np.mean((p[mask] - y[mask]) / y[mask]) * 100.0)


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmspe": rmspe(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "bias_pct": bias_pct(y_true, y_pred),
        "n": int(len(y_true)),
    }


def horizon_week(dates: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    """1..6 for a 42-day horizon (days 1-7 are week 1, etc.)."""
    days = (pd.to_datetime(dates) - origin).dt.days.to_numpy()
    return ((days - 1) // 7 + 1).astype(int)


def _eval_mask(rows: pd.DataFrame) -> np.ndarray:
    """Rows that count for forecasting metrics: open days with sales > 0."""
    return ((rows["Open"] == 1) & (rows["Sales"] > 0)).to_numpy()


def store_mean_predictions(
    rows: pd.DataFrame, prep: StorePrep, history: SalesHistory, origin_day_idx: int
) -> np.ndarray:
    """Frozen pre-origin open-day mean per store."""
    codes = prep.codes_for(rows["Store"].to_numpy())
    counts = history._cum_count[codes, origin_day_idx + 1]
    sums = history._cum_sales[codes, origin_day_idx + 1]
    means = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    global_mean = history._cum_sales[:, origin_day_idx + 1].sum() / max(
        history._cum_count[:, origin_day_idx + 1].sum(), 1
    )
    means = np.where(counts > 0, means, global_mean)
    pred = means.copy()
    open_vals = rows["Open"].to_numpy() if "Open" in rows else np.ones(len(rows))
    pred = np.where(open_vals == 1, pred, 0.0)
    return pred.astype(np.float64)


def seasonal_naive_predictions(
    rows: pd.DataFrame, prep: StorePrep, history: SalesHistory, origin_day_idx: int
) -> np.ndarray:
    """Mean of the same weekday over the last 4 available weeks before origin.

    Frozen at the origin: for each store and weekday we take the last four
    observed values at or before ``origin_day_idx`` with that weekday.
    """
    codes = prep.codes_for(rows["Store"].to_numpy())
    day_idx = history.day_index(rows["Date"])
    pred = np.zeros(len(rows), dtype=np.float64)
    sales = history.sales
    for d in np.unique(day_idx):
        sel = np.where(day_idx == d)[0]
        c = codes[sel]
        # Candidate same-weekday days: d-7, d-14, ... while <= origin.
        cand = [d - 7 * k for k in range(1, 9) if d - 7 * k >= 0]
        cand = [j for j in cand if j <= origin_day_idx]
        if cand:
            vals = sales[np.ix_(c, cand[:4])].astype(np.float64)
            pred[sel] = vals.mean(axis=1)
        else:
            est = store_mean_predictions(rows.iloc[sel], prep, history, origin_day_idx)
            pred[sel] = est
    open_vals = rows["Open"].to_numpy() if "Open" in rows else np.ones(len(rows))
    return np.where(open_vals == 1, pred, 0.0)


def fit_ridge_baseline(train_frame: pd.DataFrame, train_rows: pd.DataFrame, valid_frame: pd.DataFrame) -> np.ndarray:
    """Linear sanity baseline on calendar/promo/static + history-level features."""
    Xtr = train_frame[RIDGE_FEATURES].astype(np.float64)
    ytr = np.log1p(train_rows["Sales"].to_numpy(np.float64))
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(Xtr, ytr)
    pred_log = model.predict(valid_frame[RIDGE_FEATURES].astype(np.float64))
    return np.expm1(pred_log)
