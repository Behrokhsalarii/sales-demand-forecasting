"""Origin-frozen (direct) forecasting, submission validation, predict CLI.

Serving scheme: one forecast origin ``T`` (the last day of known sales
history).  Features for every target day combine that day's calendar /
planned-promo / static attributes with sales-history statistics frozen
at ``T``; the horizon offset is itself a feature, so a single pooled
model produces the whole 42-day path at once.  There is no recursion and
therefore no error compounding -- the trade-off, stated in the model
card, is that history features do not refresh inside the horizon.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import SalesHistory, StorePrep, build_direct_features, to_model_frame

MEDIAN = "median"
Q10 = "q10"
Q90 = "q90"


def origin_forecast(
    models: dict[str, object],
    prep: StorePrep,
    history: SalesHistory,
    origin_idx: int,
    rows: pd.DataFrame,
) -> pd.DataFrame:
    """Forecast ``rows`` (target days after ``origin_idx``) in one pass.

    Returns the input rows in their original order with ``prediction``
    and, when quantile models are supplied, ``q10``/``q90`` columns.
    Closed days (Open=0) are predicted as exactly 0.
    """
    if MEDIAN not in models:
        raise ValueError("origin_forecast needs a 'median' model.")
    if origin_idx >= history.n_days:
        raise ValueError("origin_idx is beyond the available history matrix.")
    frame = to_model_frame(build_direct_features(rows, prep, history, origin_idx), prep)
    open_flags = rows["Open"].to_numpy() if "Open" in rows else np.ones(len(rows))
    preds: dict[str, np.ndarray] = {}
    for name, model in models.items():
        p = np.expm1(np.asarray(model.predict(frame), dtype=np.float64))
        p = np.clip(p, 0.0, None)
        p = np.where(open_flags == 1, p, 0.0)
        preds[name] = p
    out = rows.copy()
    out["prediction"] = preds[MEDIAN]
    if Q10 in preds:
        out["q10"] = np.minimum(preds[Q10], preds[MEDIAN])
    if Q90 in preds:
        out["q90"] = np.maximum(preds[Q90], preds[MEDIAN])
    return out


def validate_submission(pred: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Enforce the competition submission contract. Returns a summary dict."""
    problems: list[str] = []
    if list(pred.columns) != ["Id", "Sales"]:
        problems.append(f"columns must be exactly ['Id', 'Sales'], got {list(pred.columns)}")
    if pred["Id"].duplicated().any():
        problems.append("duplicate Id values")
    if set(pred["Id"]) != set(test["Id"]):
        problems.append(f"Id set mismatch: {len(set(pred['Id']) ^ set(test['Id']))} Id(s) differ from test.csv")
    if pred["Sales"].isna().any():
        problems.append("NaN predictions present")
    if (pred["Sales"] < 0).any():
        problems.append("negative predictions present")
    merged = pred.merge(test[["Id", "Open"]], on="Id", how="left")
    closed_bad = int(((merged["Open"] == 0) & (merged["Sales"] != 0)).sum())
    if closed_bad:
        problems.append(f"{closed_bad} closed-store (Open=0) rows have non-zero prediction")
    if problems:
        raise ValueError("Invalid submission: " + "; ".join(problems))
    return {
        "rows": int(len(pred)),
        "closed_zero_rows": int((merged["Open"] == 0).sum()),
        "min_prediction_open": float(merged.loc[merged["Open"] == 1, "Sales"].min()),
        "max_prediction": float(pred["Sales"].max()),
    }


def save_artefact(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path, compress=3)
    return path


def load_artefact(path: str | Path) -> dict:
    return joblib.load(path)


def history_from_artefact(payload: dict) -> SalesHistory:
    return SalesHistory(
        payload["history_sales"],
        payload["history_open"],
        payload["history_global_start"],
    )


def forecast_with_artefact(payload: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Direct forecast from the artefact's origin (end of train history)."""
    prep: StorePrep = payload["prep"]
    history = history_from_artefact(payload)
    origin_idx = history.n_days - 1
    return origin_forecast(payload["models"], prep, history, origin_idx, rows)


def _apply_conformal_intervals(out: pd.DataFrame, factors: dict | None) -> pd.DataFrame:
    """Widen q10/q90 around the median using per-horizon-week factors."""
    if not factors or "q10" not in out.columns:
        return out
    out = out.copy()
    weeks = factors.get("by_horizon_week", {})
    for wk, k in weeks.items():
        sel = out["horizon_week"] == int(wk) if "horizon_week" in out else None
        if sel is None:
            continue
        med = out.loc[sel, "prediction"]
        out.loc[sel, "q10"] = (med - float(k) * (med - out.loc[sel, "q10"])).clip(lower=0)
        out.loc[sel, "q90"] = med + float(k) * (out.loc[sel, "q90"] - med)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forecast a Rossmann test.csv into a submission.")
    parser.add_argument("--artefact", default="models/forecast_model.joblib")
    parser.add_argument("--input", default="data/raw/test.csv", help="test.csv to forecast")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--intervals", default=None, help="Optional CSV with q10/q90 per Id.")
    args = parser.parse_args(argv)

    from .data import load_test

    payload = load_artefact(args.artefact)
    test = load_test(args.input)
    out = forecast_with_artefact(payload, test)
    origin = payload["metadata"]["train_until"]
    out["horizon_week"] = ((pd.to_datetime(out["Date"]) - pd.Timestamp(origin)).dt.days - 1) // 7 + 1
    out = _apply_conformal_intervals(out, payload["metadata"].get("conformal_factors"))

    submission = out[["Id", "prediction"]].rename(columns={"prediction": "Sales"})
    submission["Sales"] = submission["Sales"].round(2)
    submission = submission.sort_values("Id").reset_index(drop=True)
    summary = validate_submission(submission, test)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {args.output}: {summary}")
    if args.intervals:
        cols = ["Id", "prediction", "q10", "q90"]
        out.sort_values("Id")[cols].to_csv(args.intervals, index=False)
        print(f"Wrote intervals to {args.intervals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
