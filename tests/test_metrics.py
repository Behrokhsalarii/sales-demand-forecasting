"""Metric definitions, incl. the competition RMSPE (zero-sales rows excluded)."""

import numpy as np
import pandas as pd
import pytest

from salesforecast.evaluate import bias_pct, horizon_week, mae, rmse, rmspe


def test_rmspe_excludes_zero_actuals():
    y = np.array([100.0, 0.0, 200.0])
    p = np.array([110.0, 999.0, 180.0])  # middle row must be ignored
    assert rmspe(y, p) == pytest.approx(0.1)


def test_rmspe_perfect_and_worst():
    assert rmspe(np.array([10.0, 20.0]), np.array([10.0, 20.0])) == 0.0
    assert rmspe(np.array([10.0]), np.array([20.0])) == pytest.approx(1.0)


def test_rmse_mae_bias():
    y = np.array([100.0, 200.0])
    p = np.array([110.0, 190.0])
    assert rmse(y, p) == pytest.approx(10.0)
    assert mae(y, p) == pytest.approx(10.0)
    assert bias_pct(y, p) == pytest.approx(2.5)  # mean of +10% and -5%


def test_horizon_week_mapping():
    origin = pd.Timestamp("2015-06-19")
    dates = pd.Series(pd.date_range("2015-06-20", periods=14))
    weeks = horizon_week(dates, origin)
    assert weeks[:7].tolist() == [1] * 7
    assert weeks[7:].tolist() == [2] * 7
