"""Tiny synthetic panel shared by the tests (2+ stores, ambiguous dates)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from salesforecast.config import Config
from salesforecast.features import SalesHistory, StorePrep
from salesforecast.train import Panel


def make_store_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Store": [1, 2, 3],
            "StoreType": ["a", "b", "c"],
            "Assortment": ["a", "a", "b"],
            "CompetitionDistance": [1000.0, np.nan, 5000.0],
            "CompetitionOpenSinceMonth": [6.0, np.nan, 1.0],
            "CompetitionOpenSinceYear": [2012.0, np.nan, 2014.0],
            "Promo2": [1, 0, 1],
            "Promo2SinceWeek": [40.0, np.nan, 5.0],
            "Promo2SinceYear": [2014.0, np.nan, 2015.0],
            "PromoInterval": ["Jan,Apr,Jul,Oct", np.nan, "Feb,May,Aug,Nov"],
        }
    )


def make_train_df(days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2015-01-01", periods=days, freq="D")
    records = []
    base = {1: 1000.0, 2: 600.0, 3: 1500.0}
    for sid, b in base.items():
        for d in dates:
            dow = d.dayofweek  # Mon=0
            closed = (sid == 1 and dow == 6) or (d == pd.Timestamp("2015-01-01"))
            promo = 1 if (d.day % 9 == 0) else 0
            if closed:
                sales, open_flag = 0.0, 0
            else:
                level = b * (1.25 if dow >= 5 else 1.0) * (1.4 if promo else 1.0)
                sales = float(level * rng.uniform(0.9, 1.1))
                open_flag = 1
            records.append(
                {
                    "Store": sid,
                    "DayOfWeek": dow + 1,
                    "Date": d,
                    "Sales": sales,
                    "Customers": int(sales / 10) if open_flag else 0,
                    "Open": open_flag,
                    "Promo": promo,
                    "StateHoliday": "a" if d == pd.Timestamp("2015-01-01") else "0",
                    "SchoolHoliday": 0,
                }
            )
    df = pd.DataFrame(records)
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def make_mini_cfg() -> Config:
    return Config(
        horizon_days=7,
        origin_step_days=7,
        stop_origin_window_days=7,
        min_origin_offset_days=21,
        max_rounds=60,
        early_stopping_rounds=10,
    )


@pytest.fixture()
def tiny_panel() -> Panel:
    store = make_store_df()
    train = make_train_df()
    prep = StorePrep(store)
    history = SalesHistory.from_train(train, prep)
    return Panel(
        train=train,
        test=train.head(0).copy(),
        store=store,
        prep=prep,
        history=history,
        global_start=train["Date"].min(),
        train_day_idx=history.day_index(train["Date"]),
    )
