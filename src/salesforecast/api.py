"""Forecasting HTTP service.

Demo scope, stated plainly: the shipped artefact's sales history ends on
2015-07-31 (the end of the Rossmann train period), which is also the
forecast origin.  ``POST /forecast/store`` therefore forecasts future
target days from that frozen origin (history features do not refresh
inside the horizon -- see the model card).  Pointing the same code at a
live POS feed only requires replacing the history matrix in the artefact
with current sales and re-freezing the origin.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .predict import history_from_artefact, load_artefact, origin_forecast

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTEFACT = REPO_ROOT / "models" / "forecast_model.joblib"

_state: dict = {}


def _load() -> dict:
    if "payload" not in _state:
        path = Path(os.environ.get("FORECAST_MODEL_PATH", DEFAULT_ARTEFACT))
        if not path.exists():
            _state["payload"] = None
            _state["error"] = f"artefact not found at {path}"
        else:
            _state["payload"] = load_artefact(path)
            _state["error"] = None
    return _state


class HorizonDay(BaseModel):
    date: str = Field(description="YYYY-MM-DD")
    promo: int = 0
    open: int = 1
    state_holiday: str = "0"
    school_holiday: int = 0


class StoreForecastRequest(BaseModel):
    store_id: int
    days: list[HorizonDay]


def create_app() -> FastAPI:
    app = FastAPI(title="Rossmann Sales Forecasting Service", version="1.0.0")

    @app.get("/health")
    def health() -> dict:
        state = _load()
        payload = state.get("payload")
        return {
            "status": "ok" if payload else "degraded",
            "model_loaded": payload is not None,
            "train_until": payload["metadata"].get("train_until") if payload else None,
            "detail": state.get("error"),
        }

    @app.post("/forecast/store")
    def forecast_store(req: StoreForecastRequest) -> dict:
        state = _load()
        payload = state.get("payload")
        if payload is None:
            raise HTTPException(status_code=503, detail=state.get("error") or "model not loaded")
        prep = payload["prep"]
        if req.store_id not in prep.code_of:
            raise HTTPException(status_code=404, detail=f"unknown store_id {req.store_id}")
        if not req.days:
            raise HTTPException(status_code=422, detail="days must not be empty")
        rows = pd.DataFrame(
            {
                "Store": req.store_id,
                "Date": [pd.Timestamp(d.date) for d in req.days],
                "Promo": [d.promo for d in req.days],
                "Open": [d.open for d in req.days],
                "StateHoliday": [d.state_holiday for d in req.days],
                "SchoolHoliday": [d.school_holiday for d in req.days],
            }
        )
        rows = rows.sort_values("Date").reset_index(drop=True)
        try:
            history = history_from_artefact(payload)
            out = origin_forecast(payload["models"], prep, history, history.n_days - 1, rows)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        result = []
        for _, r in out.iterrows():
            item = {
                "date": str(pd.Timestamp(r["Date"]).date()),
                "open": int(r["Open"]),
                "prediction": round(float(r["prediction"]), 2),
            }
            if "q10" in out.columns:
                item["q10"] = round(float(r["q10"]), 2)
            if "q90" in out.columns:
                item["q90"] = round(float(r["q90"]), 2)
            result.append(item)
        return {"store_id": req.store_id, "forecast": result}

    return app


app = create_app()
