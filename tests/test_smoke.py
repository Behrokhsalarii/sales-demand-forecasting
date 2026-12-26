"""End-to-end smoke: pooled training + direct forecast + fold harness + API."""

import numpy as np
import pandas as pd
from conftest import make_mini_cfg

from salesforecast.predict import origin_forecast
from salesforecast.train import _fit_lgbm_fixed, build_pooled, evaluate_fold, origin_grid


def test_direct_forecast_contract(tiny_panel):
    cfg = make_mini_cfg()
    panel = tiny_panel
    origins = origin_grid(80, cfg)
    X, ydf = build_pooled(panel, origins[:6], cfg)
    y = np.log1p(ydf["Sales"].to_numpy(np.float64))
    model = _fit_lgbm_fixed(X, y, dict(cfg.lightgbm), rounds=15)
    q10 = _fit_lgbm_fixed(X, y, dict(cfg.lightgbm), rounds=15, objective="quantile", alpha=0.1)
    q90 = _fit_lgbm_fixed(X, y, dict(cfg.lightgbm), rounds=15, objective="quantile", alpha=0.9)

    origin_idx = 83  # 2015-03-25-ish, near the end of the tiny history
    rows = panel.train[panel.train_day_idx > origin_idx].reset_index(drop=True)
    assert len(rows) > 0
    out = origin_forecast({"median": model, "q10": q10, "q90": q90}, panel.prep, panel.history, origin_idx, rows)
    assert (out["prediction"] >= 0).all()
    assert (out["q10"] <= out["prediction"] + 1e-9).all()
    assert (out["q90"] >= out["prediction"] - 1e-9).all()
    closed = out["Open"] == 0
    assert (out.loc[closed, "prediction"] == 0).all()


def test_evaluate_fold_on_tiny_panel(tiny_panel):
    cfg = make_mini_cfg()
    cutoff = tiny_panel.global_start + pd.Timedelta(days=63)
    res = evaluate_fold(
        tiny_panel,
        cfg,
        str(cutoff.date()),
        dict(cfg.lightgbm),
        fit_xgb=False,
        fit_quantiles=True,
    )
    models = {r["model"] for r in res["fold_metrics"]}
    assert {"lightgbm", "store_mean_naive", "seasonal_naive", "ridge_calendar"} <= models
    for r in res["fold_metrics"]:
        assert np.isfinite(r["rmspe"])
    assert res["coverage"] is not None
    assert 0.0 <= res["coverage"]["overall_coverage"] <= 1.0


def test_api_health_and_forecast(tmp_path, monkeypatch, tiny_panel):
    import salesforecast.api as api
    from salesforecast.predict import save_artefact
    from salesforecast.train import build_pooled, origin_grid

    cfg = make_mini_cfg()
    origins = origin_grid(80, cfg)
    X, ydf = build_pooled(tiny_panel, origins[:6], cfg)
    y = np.log1p(ydf["Sales"].to_numpy(np.float64))
    payload = {
        "models": {
            "median": _fit_lgbm_fixed(X, y, dict(cfg.lightgbm), rounds=10),
            "q10": _fit_lgbm_fixed(X, y, dict(cfg.lightgbm), rounds=10, objective="quantile", alpha=0.1),
            "q90": _fit_lgbm_fixed(X, y, dict(cfg.lightgbm), rounds=10, objective="quantile", alpha=0.9),
        },
        "prep": tiny_panel.prep,
        "history_sales": tiny_panel.history.sales,
        "history_open": tiny_panel.history.open_mask,
        "history_global_start": tiny_panel.history.global_start,
        "metadata": {"train_until": "2015-03-31"},
    }
    path = tmp_path / "model.joblib"
    save_artefact(path, payload)
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(path))
    api._state.clear()

    from fastapi.testclient import TestClient

    client = TestClient(api.create_app())
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    resp = client.post(
        "/forecast/store",
        json={
            "store_id": 1,
            "days": [
                {"date": "2015-04-01", "promo": 0, "open": 1},
                {"date": "2015-04-05", "promo": 1, "open": 0},  # Sunday, closed
            ],
        },
    )
    assert resp.status_code == 200
    fc = resp.json()["forecast"]
    assert fc[1]["prediction"] == 0.0
    assert fc[0]["prediction"] >= 0

    missing = client.post("/forecast/store", json={"store_id": 999, "days": [{"date": "2015-04-01", "open": 1}]})
    assert missing.status_code == 404
    api._state.clear()
