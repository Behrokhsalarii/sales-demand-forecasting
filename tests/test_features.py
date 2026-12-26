"""Feature semantics: competition/promo2 handling, imputation, membership."""

from datetime import date

import numpy as np
import pandas as pd

from salesforecast.features import build_direct_features


def _row(store, d, promo=0):
    ts = pd.Timestamp(d)
    return {
        "Store": store,
        "Date": ts,
        "DayOfWeek": ts.dayofweek + 1,
        "Promo": promo,
        "Open": 1,
        "StateHoliday": "0",
        "SchoolHoliday": 0,
    }


def test_competition_unknown_becomes_sentinel_not_today(tiny_panel):
    rows = pd.DataFrame([_row(2, "2015-02-02"), _row(1, "2015-02-02")])
    feats = build_direct_features(rows, tiny_panel.prep, tiny_panel.history, 30)
    unknown = feats.iloc[0]
    known = feats.iloc[1]
    assert unknown["CompetitionUnknown"] == 1.0
    assert unknown["CompetitionOpenMonths"] == -1.0
    assert known["CompetitionUnknown"] == 0.0
    assert known["CompetitionOpenMonths"] > 12


def test_competition_distance_imputed_with_store_table_median(tiny_panel):
    # store distances are 1000, NaN, 5000 -> median 3000
    assert tiny_panel.prep.median_distance == 3000.0
    rows = pd.DataFrame([_row(2, "2015-02-02")])
    feats = build_direct_features(rows, tiny_panel.prep, tiny_panel.history, 30)
    assert feats.iloc[0]["CompetitionDistance"] == 3000.0
    assert feats.iloc[0]["CompetitionDistanceMissing"] == 1.0


def test_promo2_weeks_and_month_membership(tiny_panel):
    # Store 3: Promo2 since ISO week 5 of 2015, Monday = 2015-01-26.
    start = date.fromisocalendar(2015, 5, 1)
    assert start == date(2015, 1, 26)
    rows = pd.DataFrame(
        [
            _row(3, start + pd.Timedelta(days=14)),  # exactly 2 weeks after start, month Jan
            _row(3, "2015-02-09"),  # Feb is in store 3's PromoInterval
            _row(3, "2015-03-09"),  # Mar is not
            _row(2, "2015-02-09"),  # store 2 has no Promo2
        ]
    )
    feats = build_direct_features(rows, tiny_panel.prep, tiny_panel.history, 30)
    assert feats.iloc[0]["Promo2OpenWeeks"] == 2
    assert feats.iloc[0]["Promo2Active"] == 1
    assert feats.iloc[1]["IsPromo2Month"] == 1
    assert feats.iloc[2]["IsPromo2Month"] == 0
    assert feats.iloc[3]["Promo2Active"] == 0
    assert feats.iloc[3]["Promo2OpenWeeks"] == -1


def test_horizon_day_feature(tiny_panel):
    rows = pd.DataFrame([_row(1, "2015-01-31"), _row(1, "2015-02-07")])
    feats = build_direct_features(rows, tiny_panel.prep, tiny_panel.history, 29)
    # origin day idx 29 = 2015-01-30; targets are +1 and +8 days
    assert feats.iloc[0]["HorizonDay"] == 1
    assert feats.iloc[1]["HorizonDay"] == 8
    assert np.isfinite(feats.to_numpy(np.float64)).all()
