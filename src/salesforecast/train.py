"""Rolling-origin training harness (direct / origin-frozen scheme).

Protocol (frozen before any model is fit):

* A single pooled model is trained on (origin, target-day) pairs sampled
  every ``origin_step_days``.  For a pair with origin ``T`` and target
  day ``T+h``, every history feature is computed as of ``T`` only; the
  calendar/promo/static features of the target day itself are known at
  ``T``.  Serving a 42-day horizon is the same construction with one
  origin -- no recursion, no train/serve skew.
* Evaluation origins are cutoffs in ``config.yaml``.  For cutoff ``C``
  the fitting origins satisfy ``T <= C - horizon - stop_window`` and the
  early-stopping origins lie in the next ``stop_origin_window_days``;
  all of their targets are ``<= C``.  The evaluated block ``(C, C+42]``
  is therefore untouched by fitting or round-count selection.
* Hyperparameters are selected on the first cutoff's stop origins only,
  then frozen for all folds (fold 1 is mildly optimistic; folds 2-3 are
  clean -- stated wherever the numbers appear).
* The shipped model early-stops on the final origin block, then refits
  on *all* pooled origins with those round counts and forecasts
  test.csv from origin 2015-07-31.

Why direct rather than recursive?  A recursive variant (feeding each
day's prediction back through the lag features) was implemented and
evaluated first: contemporaneous-style week-1 error was competitive,
but compounding through the lag features degraded weeks 3-6 badly
(measured in the model card).  For a 42-day horizon the direct scheme
is both cleaner to reason about and empirically better here.

Run:  ``python -m salesforecast.train --data-dir data/raw --out-dir .``
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb_model

from . import data as data_mod
from .config import Config, load_config
from .evaluate import (
    fit_ridge_baseline,
    horizon_week,
    metrics_dict,
    rmspe,
    seasonal_naive_predictions,
    store_mean_predictions,
)
from .features import (
    SalesHistory,
    StorePrep,
    build_direct_features,
    to_model_frame,
)
from .predict import (
    MEDIAN,
    Q10,
    Q90,
    origin_forecast,
    save_artefact,
    validate_submission,
)
from .predict import load_artefact as joblib_load


def _release_memory(tag: str = "") -> None:
    """Return freed arenas to the OS; report peak RSS.

    The pooled direct training frame is >1M rows and boosting libraries
    allocate large temporary buffers.  Without trimming, glibc keeps
    freed blocks in per-thread arenas and the *next* fit can OOM even
    though live data is smaller.  malloc_trim makes room for the next fit.
    """
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    if tag:
        print(f"[mem] {tag}: peak RSS {_peak_memory_mb():.0f} MB", flush=True)


MODEL_LIGHTGBM = "lightgbm"
MODEL_XGBOOST = "xgboost"


@dataclass
class Panel:
    train: pd.DataFrame
    test: pd.DataFrame
    store: pd.DataFrame
    prep: StorePrep
    history: SalesHistory
    global_start: pd.Timestamp
    train_day_idx: np.ndarray


def prepare_panel(data_dir: str | Path) -> Panel:
    train, test, store = data_mod.load_all(data_dir)
    prep = StorePrep(store)
    history = SalesHistory.from_train(train, prep)
    return Panel(
        train=train,
        test=test,
        store=store,
        prep=prep,
        history=history,
        global_start=train["Date"].min(),
        train_day_idx=history.day_index(train["Date"]),
    )


def truncate_history(history: SalesHistory, origin_day_idx: int) -> SalesHistory:
    """History matrix truncated at the origin (inclusive). No future actuals."""
    return SalesHistory(
        history.sales[:, : origin_day_idx + 1].copy(),
        history.open_mask[:, : origin_day_idx + 1].copy(),
        history.global_start,
    )


def origin_grid(max_origin_idx: int, cfg: Config) -> list[int]:
    start = cfg.min_origin_offset_days
    return list(range(start, int(max_origin_idx) + 1, cfg.origin_step_days))


def split_origins(origins: list[int], cutoff_idx: int, cfg: Config) -> tuple[list[int], list[int]]:
    """(fit_origins, stop_origins) whose targets never cross the cutoff."""
    max_origin = cutoff_idx - cfg.horizon_days
    stop = [t for t in origins if max_origin - cfg.stop_origin_window_days < t <= max_origin]
    fit = [t for t in origins if t <= max_origin - cfg.stop_origin_window_days]
    if not fit or not stop:
        raise ValueError(f"Origin split empty at cutoff idx {cutoff_idx}: fit={len(fit)} stop={len(stop)}")
    return fit, stop


def build_pooled(panel: Panel, origins: list[int], cfg: Config):
    """Pooled (origin, target-day) training rows. Returns (X, targets)."""
    frames, targets = [], []
    train = panel.train
    day_idx = panel.train_day_idx
    for T in origins:
        sel = (day_idx > T) & (day_idx <= T + cfg.horizon_days)
        rows = train.loc[sel].reset_index(drop=True)
        if rows.empty:
            continue
        feats = build_direct_features(rows, panel.prep, panel.history, T)
        frames.append(feats)
        targets.append(
            pd.DataFrame(
                {
                    "Sales": rows["Sales"].to_numpy(np.float64),
                    "Open": rows["Open"].to_numpy(),
                    "Date": rows["Date"].to_numpy(),
                    "StoreId": rows["Store"].to_numpy(),
                    "OriginIdx": T,
                }
            )
        )
    X = to_model_frame(pd.concat(frames, axis=0, ignore_index=True), panel.prep)
    ydf = pd.concat(targets, axis=0, ignore_index=True)
    keep = ((ydf["Open"] == 1) & (ydf["Sales"] > 0)).to_numpy()
    X = X.loc[keep].reset_index(drop=True)
    ydf = ydf.loc[keep].reset_index(drop=True)
    del frames, targets
    _release_memory()
    return X, ydf


def _fit_lgbm(X, y, Xva, yva, params, max_rounds, early_stop, objective=None, alpha=None):
    p = dict(params)
    if objective is not None:
        p["objective"] = objective
    if alpha is not None:
        p["alpha"] = alpha
    est = lgb.LGBMRegressor(n_estimators=max_rounds, **p)
    est.fit(
        X,
        y,
        eval_X=Xva,
        eval_y=yva,
        callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.log_evaluation(0)],
    )
    return est, int(est.best_iteration_)


def _fit_xgb(X, y, Xva, yva, params, max_rounds, early_stop):
    est = xgb_model.XGBRegressor(n_estimators=max_rounds, early_stopping_rounds=early_stop, **params)
    est.fit(X, y, eval_set=[(Xva, yva)], verbose=False)
    return est, int(getattr(est, "best_iteration_", est.best_iteration))


def _fit_lgbm_fixed(X, y, params, rounds, objective=None, alpha=None):
    p = dict(params)
    if objective is not None:
        p["objective"] = objective
    if alpha is not None:
        p["alpha"] = alpha
    est = lgb.LGBMRegressor(n_estimators=max(10, rounds), **p)
    est.fit(X, y)
    return est


def _tuning(panel: Panel, cfg: Config, origin_str: str) -> tuple[dict, pd.DataFrame]:
    """Pick LightGBM hyperparameters on the first cutoff's stop origins."""
    cutoff_idx = int((pd.Timestamp(origin_str) - panel.global_start).days)
    origins = origin_grid(cutoff_idx - cfg.horizon_days, cfg)
    fit_o, stop_o = split_origins(origins, cutoff_idx, cfg)
    X, ydf = build_pooled(panel, fit_o, cfg)
    y = np.log1p(ydf["Sales"].to_numpy(np.float64))
    Xva, yva_df = build_pooled(panel, stop_o, cfg)
    yva = np.log1p(yva_df["Sales"].to_numpy(np.float64))
    yva_true = yva_df["Sales"].to_numpy(np.float64)
    records, best_params, best_score = [], None, np.inf
    for cand in cfg.tuning_candidates:
        params = dict(cfg.lightgbm)
        params.update(cand)
        est, best = _fit_lgbm(X, y, Xva, yva, params, cfg.max_rounds, cfg.early_stopping_rounds)
        pred = np.clip(np.expm1(est.predict(Xva)), 0, None)
        score = rmspe(yva_true, pred)
        records.append({**cand, "best_iter": best, "stop_rmspe": score})
        print(
            f"[tuning] leaves={cand.get('num_leaves')} lr={cand.get('learning_rate')} "
            f"min_child={cand.get('min_child_samples')} best_iter={best} stop_rmspe={score:.4f}",
            flush=True,
        )
        if score < best_score:
            best_score, best_params = score, params
        del est
        _release_memory("tuning candidate done")
    return best_params, pd.DataFrame(records)


def evaluate_fold(
    panel: Panel,
    cfg: Config,
    origin_str: str,
    lgbm_params: dict,
    fit_xgb: bool = True,
    fit_quantiles: bool = True,
) -> dict:
    cutoff = pd.Timestamp(origin_str)
    cutoff_idx = int((cutoff - panel.global_start).days)
    origins = origin_grid(cutoff_idx - cfg.horizon_days, cfg)
    fit_o, stop_o = split_origins(origins, cutoff_idx, cfg)
    X, ydf = build_pooled(panel, fit_o, cfg)
    y = np.log1p(ydf["Sales"].to_numpy(np.float64))
    Xva, yva_df = build_pooled(panel, stop_o, cfg)
    yva = np.log1p(yva_df["Sales"].to_numpy(np.float64))
    print(
        f"[fold {origin_str}] fit rows={len(X)} ({len(fit_o)} origins), stop rows={len(Xva)} ({len(stop_o)} origins)",
        flush=True,
    )

    info = {"origin": origin_str, "n_fit_rows": int(len(X)), "n_stop_rows": int(len(Xva)), "best_iter": {}}
    models: dict[str, object] = {}
    est, best = _fit_lgbm(X, y, Xva, yva, lgbm_params, cfg.max_rounds, cfg.early_stopping_rounds)
    models[MEDIAN] = est
    info["best_iter"][MODEL_LIGHTGBM] = best
    print(f"[fold {origin_str}] lightgbm best_iter={best}", flush=True)
    _release_memory(f"fold {origin_str} after lightgbm")

    xgb_est = None
    if fit_xgb:
        xgb_est, xbest = _fit_xgb(
            X, y, Xva, yva, cfg.xgboost, min(cfg.max_rounds, cfg.xgboost_max_rounds), cfg.early_stopping_rounds
        )
        info["best_iter"][MODEL_XGBOOST] = xbest
        print(f"[fold {origin_str}] xgboost best_iter={xbest}", flush=True)
        _release_memory(f"fold {origin_str} after xgboost")
    q_models: dict[str, object] = {}
    if fit_quantiles:
        for name, alpha in ((Q10, cfg.quantile_levels[0]), (Q90, cfg.quantile_levels[1])):
            qest, qbest = _fit_lgbm(
                X,
                y,
                Xva,
                yva,
                lgbm_params,
                cfg.max_rounds,
                cfg.early_stopping_rounds,
                objective="quantile",
                alpha=alpha,
            )
            q_models[name] = qest
            info["best_iter"][name] = qbest
            print(f"[fold {origin_str}] quantile {alpha} best_iter={qbest}", flush=True)
            _release_memory(f"fold {origin_str} after quantile {alpha}")

    valid_rows = panel.train[
        (panel.train_day_idx > cutoff_idx) & (panel.train_day_idx <= cutoff_idx + cfg.horizon_days)
    ].reset_index(drop=True)
    hist_trunc = truncate_history(panel.history, cutoff_idx)

    fore_models = {MEDIAN: models[MEDIAN], **q_models}
    rec = origin_forecast(fore_models, panel.prep, hist_trunc, cutoff_idx, valid_rows)
    preds: dict[str, np.ndarray] = {MODEL_LIGHTGBM: rec["prediction"].to_numpy(np.float64)}
    if Q10 in rec.columns:
        preds[Q10] = rec["q10"].to_numpy(np.float64)
        preds[Q90] = rec["q90"].to_numpy(np.float64)
    if xgb_est is not None:
        rec_x = origin_forecast({MEDIAN: xgb_est}, panel.prep, hist_trunc, cutoff_idx, valid_rows)
        preds[MODEL_XGBOOST] = rec_x["prediction"].to_numpy(np.float64)

    preds["store_mean_naive"] = store_mean_predictions(valid_rows, panel.prep, hist_trunc, cutoff_idx)
    preds["seasonal_naive"] = seasonal_naive_predictions(valid_rows, panel.prep, hist_trunc, cutoff_idx)
    valid_frame = to_model_frame(build_direct_features(valid_rows, panel.prep, hist_trunc, cutoff_idx), panel.prep)
    ridge_pred = np.clip(fit_ridge_baseline(X, ydf, valid_frame), 0, None)
    preds["ridge_calendar"] = np.where(valid_rows["Open"].to_numpy() == 1, ridge_pred, 0.0)

    y_true = valid_rows["Sales"].to_numpy(np.float64)
    eval_mask = ((valid_rows["Open"] == 1) & (valid_rows["Sales"] > 0)).to_numpy()
    weeks = horizon_week(valid_rows["Date"], cutoff)

    fold_metrics = []
    for name, p in preds.items():
        if name in (Q10, Q90):
            continue
        fold_metrics.append({"model": name, **metrics_dict(y_true[eval_mask], p[eval_mask])})
    horizon_records = []
    for name, p in preds.items():
        if name in (Q10, Q90):
            continue
        for wk in range(1, cfg.horizon_days // 7 + 1):
            sel = eval_mask & (weeks == wk)
            if sel.sum() == 0:
                continue
            horizon_records.append(
                {
                    "model": name,
                    "horizon_week": wk,
                    "rmspe": rmspe(y_true[sel], p[sel]),
                    "bias_pct": float(np.mean((p[sel] - y_true[sel]) / y_true[sel]) * 100),
                    "n": int(sel.sum()),
                }
            )

    coverage = None
    if Q10 in preds and Q90 in preds:
        lo, hi = preds[Q10], preds[Q90]
        cov_rows = []
        for wk in range(1, cfg.horizon_days // 7 + 1):
            sel = eval_mask & (weeks == wk)
            if sel.sum() == 0:
                continue
            cov_rows.append(
                {
                    "horizon_week": wk,
                    "coverage": float(np.mean((y_true[sel] >= lo[sel]) & (y_true[sel] <= hi[sel]))),
                    "mean_width": float(np.mean(hi[sel] - lo[sel])),
                    "mean_width_pct_of_actual": float(np.mean((hi[sel] - lo[sel]) / y_true[sel]) * 100),
                    "n": int(sel.sum()),
                }
            )
        coverage = {
            "overall_coverage": float(
                np.mean((y_true[eval_mask] >= lo[eval_mask]) & (y_true[eval_mask] <= hi[eval_mask]))
            ),
            "overall_mean_width": float(np.mean(hi[eval_mask] - lo[eval_mask])),
            "by_week": cov_rows,
        }

    fold_preds = valid_rows[["Store", "Date", "Sales", "Open", "Promo"]].copy()
    fold_preds["horizon_week"] = weeks
    for name, p in preds.items():
        fold_preds[f"pred_{name}"] = np.round(p, 2)
    info.update(
        {"fold_metrics": fold_metrics, "horizon": horizon_records, "coverage": coverage, "fold_preds": fold_preds}
    )
    del X, Xva, models, xgb_est, q_models, valid_frame
    gc.collect()
    return info


def conformal_factors(fold: dict, cfg: Config, target_coverage: float = 0.80) -> dict:
    """Per-horizon-week interval expansion factors calibrated on one fold.

    Calibrating on the last fold and applying to the test horizon is a
    deliberate, documented choice: the factors use only data available
    before the test origin.  Coverage reported in fold_metrics remains
    the raw (uncalibrated) out-of-sample number.
    """
    df = fold["fold_preds"]
    sel_all = (df["Open"] == 1) & (df["Sales"] > 0)
    factors: dict[str, float] = {}
    for wk in range(1, cfg.horizon_days // 7 + 1):
        sub = df[sel_all & (df["horizon_week"] == wk)]
        if len(sub) == 0:
            continue
        y = sub["Sales"].to_numpy(np.float64)
        med = sub["pred_lightgbm"].to_numpy(np.float64)
        lo = sub["pred_q10"].to_numpy(np.float64)
        hi = sub["pred_q90"].to_numpy(np.float64)
        chosen = 3.0
        for k in np.arange(1.0, 3.01, 0.1):
            lo_k = np.clip(med - k * (med - lo), 0, None)
            hi_k = med + k * (hi - med)
            if np.mean((y >= lo_k) & (y <= hi_k)) >= target_coverage:
                chosen = float(round(k, 1))
                break
        factors[str(wk)] = chosen
    return {"target_coverage": target_coverage, "by_horizon_week": factors, "calibrated_on_origin": fold["origin"]}


def _simulate_store(demand, level, lead, review, holding_c, stockout_c):
    horizon = len(demand)
    window = lead + review
    inv = float(level[:window].sum())
    pipeline: dict[int, float] = {}
    stockout = 0.0
    holding = 0.0
    total_demand = 0.0
    for t in range(horizon):
        inv += pipeline.pop(t, 0.0)
        d = float(demand[t])
        total_demand += d
        sold = min(inv, d)
        stockout += d - sold
        inv -= sold
        holding += inv
        if (t + 1) % review == 0:
            future = level[t + 1 : t + 1 + window]
            target = float(future.sum()) if len(future) else float(level[-window:].sum())
            order = max(0.0, target - inv - sum(pipeline.values()))
            arrive = t + lead
            if arrive < horizon:
                pipeline[arrive] = pipeline.get(arrive, 0.0) + order
    fill = 1.0 - stockout / total_demand if total_demand > 0 else 1.0
    return {
        "stockout_units": stockout,
        "holding_unit_days": holding,
        "fill_rate": fill,
        "total_cost": stockout * stockout_c + holding * holding_c,
        "ending_inventory": inv,
    }


def inventory_simulation(fold_preds: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Order-up-to simulation on the last rolling-origin fold.

    Demand and forecasts are in euros of daily sales (the dataset has no
    unit prices or margins), so costs are illustrative placeholders per
    euro of unmet demand / held demand-day, varied over scenarios.
    """
    inv_cfg = cfg.inventory
    lead, review = inv_cfg.lead_time_days, inv_cfg.review_period_days
    records = []
    grouped = {sid: g.sort_values("Date") for sid, g in fold_preds.groupby("Store")}
    for policy, col in (("median", "pred_lightgbm"), ("q90_safety", "pred_q90")):
        agg = {"stockout_units": 0.0, "holding_unit_days": 0.0, "demand": 0.0, "ending": 0.0}
        for _, g in grouped.items():
            demand = g["Sales"].to_numpy(np.float64)
            level = g[col].to_numpy(np.float64)
            res = _simulate_store(demand, level, lead, review, 0.0, 0.0)
            agg["stockout_units"] += res["stockout_units"]
            agg["holding_unit_days"] += res["holding_unit_days"]
            agg["demand"] += float(demand.sum())
            agg["ending"] += res["ending_inventory"]
        for sc in inv_cfg.stockout_costs_per_unit:
            records.append(
                {
                    "policy": policy,
                    "stockout_cost_per_unit": sc,
                    "holding_cost_per_unit_day": inv_cfg.holding_cost_per_unit_day,
                    "lead_time_days": lead,
                    "review_period_days": review,
                    "stockout_units": round(agg["stockout_units"], 1),
                    "fill_rate": round(1 - agg["stockout_units"] / agg["demand"], 4) if agg["demand"] else 1.0,
                    "holding_unit_days": round(agg["holding_unit_days"], 1),
                    "ending_inventory": round(agg["ending"], 1),
                    "total_cost": round(
                        agg["stockout_units"] * sc + agg["holding_unit_days"] * inv_cfg.holding_cost_per_unit_day, 1
                    ),
                }
            )
    return pd.DataFrame(records)


def train_final(panel: Panel, cfg: Config, lgbm_params: dict) -> dict:
    """Early-stop on the final origin block, refit on all pooled origins."""
    last_idx = panel.history.n_days - 1
    origins = origin_grid(last_idx - cfg.horizon_days, cfg)
    fit_o, stop_o = split_origins(origins, last_idx, cfg)
    X, ydf = build_pooled(panel, fit_o, cfg)
    y = np.log1p(ydf["Sales"].to_numpy(np.float64))
    Xva, yva_df = build_pooled(panel, stop_o, cfg)
    yva = np.log1p(yva_df["Sales"].to_numpy(np.float64))
    rounds: dict[str, int] = {}
    _, rounds[MEDIAN] = _fit_lgbm(X, y, Xva, yva, lgbm_params, cfg.max_rounds, cfg.early_stopping_rounds)
    for name, alpha in ((Q10, cfg.quantile_levels[0]), (Q90, cfg.quantile_levels[1])):
        _, rounds[name] = _fit_lgbm(
            X, y, Xva, yva, lgbm_params, cfg.max_rounds, cfg.early_stopping_rounds, objective="quantile", alpha=alpha
        )
    print(f"[final] chosen rounds: {rounds}", flush=True)
    del X, Xva, ydf, yva_df
    _release_memory("final early-stopped fits done")
    Xall, yall_df = build_pooled(panel, origins, cfg)
    yall = np.log1p(yall_df["Sales"].to_numpy(np.float64))
    models = {MEDIAN: _fit_lgbm_fixed(Xall, yall, lgbm_params, rounds[MEDIAN])}
    _release_memory("final refit median done")
    models[Q10] = _fit_lgbm_fixed(
        Xall, yall, lgbm_params, rounds[Q10], objective="quantile", alpha=cfg.quantile_levels[0]
    )
    _release_memory("final refit q10 done")
    models[Q90] = _fit_lgbm_fixed(
        Xall, yall, lgbm_params, rounds[Q90], objective="quantile", alpha=cfg.quantile_levels[1]
    )
    return {
        "models": models,
        "prep": panel.prep,
        "history_sales": panel.history.sales,
        "history_open": panel.history.open_mask,
        "history_global_start": panel.history.global_start,
        "chosen_rounds": rounds,
        "lgbm_params": {k: v for k, v in lgbm_params.items()},
    }


def make_figures(fold_results: list[dict], horizon_df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for model, g in horizon_df.groupby("model"):
        agg = g.groupby("horizon_week")["rmspe"].mean()
        ax.plot(agg.index, agg.values, marker="o", label=model)
    ax.set_xlabel("Horizon week")
    ax.set_ylabel("RMSPE (mean across folds)")
    ax.set_title("Direct forecast error by horizon week")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "horizon_decay.png", dpi=160)
    plt.close(fig)

    last = fold_results[-1]["fold_preds"]
    counts = last[(last["Open"] == 1)].groupby("Store")["Sales"].agg(["count", "mean"])
    eligible = counts[counts["count"] >= 35].sort_values("mean", ascending=False)
    if len(eligible):
        sid = int(eligible.index[0])
        g = last[last["Store"] == sid].sort_values("Date")
        fig, ax = plt.subplots(figsize=(9, 4.2))
        open_g = g[g["Open"] == 1]
        ax.plot(open_g["Date"], open_g["Sales"], color="#333333", lw=1.2, label="Actual (open days)")
        if "pred_q90" in g:
            ax.fill_between(g["Date"], g["pred_q10"], g["pred_q90"], color="#f4a259", alpha=0.35, label="10-90% band")
        ax.plot(g["Date"], g["pred_lightgbm"], color="#1d3557", lw=1.6, label="Direct forecast (median)")
        origin = pd.Timestamp(fold_results[-1]["origin"])
        ax.axvline(origin, color="#c0392b", ls="--", lw=1.2, label="Forecast origin")
        ax.set_title(f"Store {sid}: last-origin direct forecast vs actuals")
        ax.set_ylabel("Daily sales")
        ax.legend(frameon=False, fontsize=8)
        fig.autofmt_xdate(rotation=25)
        fig.tight_layout()
        fig.savefig(out_dir / "forecast_example_store.png", dpi=160)
        plt.close(fig)


def _peak_memory_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fast_cfg(cfg: Config, origins: list[str]) -> Config:
    return Config(
        seed=cfg.seed,
        horizon_days=cfg.horizon_days,
        origins=tuple(origins),
        origin_step_days=max(cfg.origin_step_days, 42),
        stop_origin_window_days=cfg.stop_origin_window_days,
        min_origin_offset_days=cfg.min_origin_offset_days,
        quantile_levels=cfg.quantile_levels,
        lightgbm=dict(cfg.lightgbm),
        xgboost=dict(cfg.xgboost),
        max_rounds=250,
        early_stopping_rounds=40,
        tuning_candidates=cfg.tuning_candidates,
        inventory=cfg.inventory,
    )


def _worker_env() -> dict:
    import os

    env = dict(os.environ)
    env["MALLOC_ARENA_MAX"] = "1"
    return env


def _run_worker(kind: str, out_dir: Path, data_dir: Path, config_path: str, extra: list[str]) -> None:
    """Run one pipeline phase in a fresh subprocess (memory isolation).

    Boosting libraries retain heap arenas across fits; on a 2 GB box the
    accumulated footprint of phase A+B starves phase C even though each
    phase fits alone.  Phase isolation makes peak memory that of the
    largest single phase and keeps phases independently rerunnable.
    """
    import subprocess
    import sys as _sys

    cmd = [
        _sys.executable,
        "-m",
        "salesforecast.train",
        kind,
        *extra,
        "--data-dir",
        str(data_dir),
        "--config",
        str(config_path),
        "--out-dir",
        str(out_dir),
    ]
    print(f"[phase] running {kind} in a fresh subprocess", flush=True)
    subprocess.run(cmd, check=True, env=_worker_env())


def _final_worker(args) -> int:
    cfg = load_config(args.config)
    panel = prepare_panel(args.data_dir)
    spec = json.loads(Path(args.worker_params).read_text())
    if spec.get("fast"):
        cfg = _fast_cfg(cfg, spec["origins"])
    payload = train_final(panel, cfg, spec["lgbm_params"])
    payload["metadata"] = {
        "train_until": str(panel.train["Date"].max().date()),
        "scheme": "direct origin-frozen, pooled origins",
        "origins": spec["origins"],
        "conformal_factors": spec["conformal"],
        "seed": cfg.seed,
        "quantile_levels": list(cfg.quantile_levels),
    }
    save_artefact(Path(args.out_dir) / "models" / "forecast_model.joblib", payload)
    print("[worker] final model saved", flush=True)
    return 0


def _tuning_worker(args) -> int:
    cfg = load_config(args.config)
    panel = prepare_panel(args.data_dir)
    spec = json.loads(Path(args.worker_params).read_text())
    best_params, tuning_df = _tuning(panel, cfg, spec["origins"][0])
    reports = Path(args.out_dir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    tuning_df.to_csv(reports / "tuning.csv", index=False)
    out = {"lgbm_params": {k: v for k, v in best_params.items()}}
    Path(args.worker_out).write_text(json.dumps(out))
    print("[worker] tuning saved", flush=True)
    return 0


def _fold_worker(args) -> int:
    """One rolling-origin fold in a fresh process (memory isolation)."""
    cfg = load_config(args.config)
    panel = prepare_panel(args.data_dir)
    spec = json.loads(Path(args.worker_params).read_text())
    fast = bool(spec.get("fast", False))
    cfg_use = _fast_cfg(cfg, [spec["origin"]]) if fast else cfg
    out_dir = Path(args.out_dir)
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    res = evaluate_fold(
        panel,
        cfg_use,
        spec["origin"],
        spec["lgbm_params"],
        fit_xgb=not fast,
        fit_quantiles=True,
    )
    origin = res["origin"]
    pd.DataFrame(res["fold_metrics"]).assign(origin=origin).to_csv(reports / f"_fold_metrics_{origin}.csv", index=False)
    pd.DataFrame(res["horizon"]).assign(origin=origin).to_csv(reports / f"_horizon_{origin}.csv", index=False)
    res["fold_preds"].to_csv(reports / f"predictions_{origin}.csv", index=False)
    partial = {"best_iter": res["best_iter"], "coverage": res["coverage"]}
    Path(args.worker_out).write_text(json.dumps(partial, default=str))
    print(f"[worker] fold {origin} saved", flush=True)
    return 0


def run_all(
    out_dir: Path,
    data_dir: Path,
    cfg: Config,
    profile: str = "full",
    skip_tuning: bool = False,
    config_path: str = "config/config.yaml",
) -> dict:
    """Orchestrate tuning -> folds -> final model as isolated subprocesses.

    This process stays light (it never builds a pooled training frame);
    each phase runs fresh, which bounds peak memory to the largest
    single phase and lets any phase be rerun independently.
    """
    started = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    data_dir = Path(data_dir).resolve()
    config_path = str(Path(config_path).resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    reports = out_dir / "reports"
    fast = profile == "fast"
    origins = list(cfg.origins[-1:]) if fast else list(cfg.origins)
    cfg_use = _fast_cfg(cfg, origins) if fast else cfg

    tmp_params = out_dir / "models" / "_phase_params.json"
    tmp_out = out_dir / "models" / "_phase_out.json"

    # Phase A: tuning on the first origin's stop block (skipped fast/--skip-tuning)
    lgbm_params = dict(cfg_use.lightgbm)
    if not skip_tuning and not fast:
        tmp_params.write_text(json.dumps({"origins": origins}))
        _run_worker(
            "--worker-tuning",
            out_dir,
            data_dir,
            config_path,
            ["--worker-params", str(tmp_params), "--worker-out", str(tmp_out)],
        )
        lgbm_params = json.loads(tmp_out.read_text())["lgbm_params"]

    # Phase B: rolling-origin folds, one fresh subprocess per fold.
    # (Sequential folds in one process accumulate allocator arenas and
    # can OOM late in the run on a 2 GB box; per-fold isolation bounds
    # peak memory to a single fold and lets a failed fold rerun alone.)
    fold_partials: list[dict] = []
    for origin in origins:
        spec = {"lgbm_params": lgbm_params, "origin": origin, "fast": fast}
        tmp_params.write_text(json.dumps(spec))
        _run_worker(
            "--worker-folds",
            out_dir,
            data_dir,
            config_path,
            ["--worker-params", str(tmp_params), "--worker-out", str(tmp_out)],
        )
        fold_partials.append(json.loads(tmp_out.read_text()))

    fold_df = pd.concat([pd.read_csv(reports / f"_fold_metrics_{o}.csv") for o in origins], ignore_index=True)
    horizon_df = pd.concat([pd.read_csv(reports / f"_horizon_{o}.csv") for o in origins], ignore_index=True)
    fold_df.to_csv(reports / "fold_metrics.csv", index=False)
    horizon_df.to_csv(reports / "horizon_metrics.csv", index=False)
    fold_rows = fold_df.to_dict(orient="records")

    summary: dict = {}
    if len(fold_df):
        agg = fold_df.groupby("model")["rmspe"].agg(["mean", "std", "count"])
        summary = {
            m: {
                "rmspe_mean": float(v["mean"]),
                "rmspe_std": float(v["std"]) if pd.notna(v["std"]) else 0.0,
                "n_folds": int(v["count"]),
            }
            for m, v in agg.iterrows()
        }
    coverage_by_fold = {o: fp.get("coverage") for o, fp in zip(origins, fold_partials, strict=True)}
    last_preds = pd.read_csv(reports / f"predictions_{origins[-1]}.csv", parse_dates=["Date"])
    last_fold = {"origin": origins[-1], "fold_preds": last_preds}
    conformal = conformal_factors(last_fold, cfg_use)
    inv_df = inventory_simulation(last_preds, cfg_use)
    inv_records = inv_df.to_dict(orient="records")
    cov_rows = []
    for origin_name, cov in coverage_by_fold.items():
        if cov:
            for row in cov["by_week"]:
                cov_rows.append({"origin": origin_name, **row})
    pd.DataFrame(cov_rows).to_csv(reports / "interval_coverage.csv", index=False)
    inv_df.to_csv(reports / "inventory_simulation.csv", index=False)
    last_preds.to_csv(reports / "predictions_last_fold.csv", index=False)
    make_figures([last_fold], horizon_df, reports / "figures")
    partial = {
        "summary_by_model": summary,
        "coverage_by_fold": coverage_by_fold,
        "fold_best_iters": {o: fp.get("best_iter", {}) for o, fp in zip(origins, fold_partials, strict=True)},
    }
    for o in origins:
        (reports / f"_fold_metrics_{o}.csv").unlink(missing_ok=True)
        (reports / f"_horizon_{o}.csv").unlink(missing_ok=True)
        if o != origins[-1]:
            (reports / f"predictions_{o}.csv").unlink(missing_ok=True)

    # Phase C: shipped final model, fresh process
    spec = {"lgbm_params": lgbm_params, "conformal": conformal, "origins": origins, "fast": fast}
    tmp_params.write_text(json.dumps(spec))
    _run_worker("--worker-final", out_dir, data_dir, config_path, ["--worker-params", str(tmp_params)])
    payload = joblib_load(out_dir / "models" / "forecast_model.joblib")

    from .data import load_test
    from .predict import forecast_with_artefact

    test = load_test(data_dir / "test.csv")
    test_out = forecast_with_artefact(payload, test)
    submission = test_out[["Id", "prediction"]].rename(columns={"prediction": "Sales"})
    submission["Sales"] = submission["Sales"].round(2)
    submission = submission.sort_values("Id").reset_index(drop=True)
    sub_summary = validate_submission(submission, test)
    submission.to_csv(out_dir / "submission.csv", index=False)
    test_out.to_csv(reports / "test_forecast_intervals.csv", index=False)

    metadata = {
        "scheme": f"direct origin-frozen, pooled origins every {cfg_use.origin_step_days} days",
        "train_until": payload["metadata"]["train_until"],
        "eval_origins": origins,
        "chosen_rounds_final": payload["chosen_rounds"],
        "lgbm_params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in payload["lgbm_params"].items()},
        "conformal_factors": conformal,
        "submission_validation": sub_summary,
        "versions": {
            "python": __import__("sys").version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb_model.__version__,
        },
        "data_hashes": data_mod.data_hashes(data_dir),
    }
    (out_dir / "models" / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))

    metrics = {
        "profile": profile,
        "scheme": "direct origin-frozen",
        "origins": origins,
        "summary_by_model": partial["summary_by_model"],
        "fold_metrics": fold_rows,
        "coverage_by_fold": partial["coverage_by_fold"],
        "conformal_factors": conformal,
        "tuning_best_params": {
            k: v for k, v in lgbm_params.items() if k in ("num_leaves", "learning_rate", "min_child_samples")
        },
        "inventory_simulation": inv_records,
        "submission_validation": sub_summary,
        "fold_best_iters": partial["fold_best_iters"],
        "timing": {
            "wall_clock_seconds": round(time.perf_counter() - started, 1),
            "peak_memory_mb": round(_peak_memory_mb(), 1),
        },
        "data_hashes": metadata["data_hashes"],
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    tmp_params.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    print(json.dumps(partial["summary_by_model"], indent=2))
    wall = metrics["timing"]["wall_clock_seconds"]
    print(f"Done in {wall}s (phases run isolated)")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the rolling-origin sales forecaster.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--profile", choices=["full", "fast"], default="full")
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--worker-final", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-tuning", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-folds", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-params", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_final:
        return _final_worker(args)
    if args.worker_tuning:
        return _tuning_worker(args)
    if args.worker_folds:
        return _fold_worker(args)
    cfg = load_config(args.config)
    run_all(
        Path(args.out_dir),
        Path(args.data_dir),
        cfg,
        profile=args.profile,
        skip_tuning=args.skip_tuning,
        config_path=args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
