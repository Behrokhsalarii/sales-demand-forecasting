"""Date-parsing regression tests.

train.csv dates are DD/MM/YY; test.csv dates are ISO.  The original
project parsed both without a format, corrupting 36.21% of train rows.
These tests pin the explicit formats with ambiguous dates (day <= 12).
"""

from pathlib import Path

import pandas as pd
import pytest

from salesforecast.data import (
    assert_dayofweek_consistency,
    load_all,
    parse_test_dates,
    parse_train_dates,
)

REPO = Path(__file__).resolve().parents[1]
REAL_DATA = REPO / "data" / "raw"


def test_train_dates_day_first_ambiguous():
    s = pd.Series(["05/06/15", "12/07/15", "31/07/15", "01/01/15", "09/12/14"])
    got = parse_train_dates(s).dt.strftime("%Y-%m-%d").tolist()
    assert got == ["2015-06-05", "2015-07-12", "2015-07-31", "2015-01-01", "2014-12-09"]


def test_test_dates_iso():
    s = pd.Series(["2015-09-17", "2015-08-01"])
    got = parse_test_dates(s).dt.strftime("%Y-%m-%d").tolist()
    assert got == ["2015-09-17", "2015-08-01"]


def test_dayofweek_consistency_catches_corruption():
    dates = pd.date_range("2015-06-01", periods=7)  # Mon..Sun
    df = pd.DataFrame({"Date": dates, "DayOfWeek": list(range(1, 8))})
    assert_dayofweek_consistency(df, "ok")  # should not raise
    df.loc[2, "DayOfWeek"] = 7  # corrupt one row (as month-first parsing would)
    with pytest.raises(ValueError, match="disagrees"):
        assert_dayofweek_consistency(df, "bad")


@pytest.mark.skipif(not (REAL_DATA / "train.csv").exists(), reason="real data not present")
def test_real_files_integrity():
    train, test, store = load_all(REAL_DATA)
    assert len(train) == 1_017_209
    assert len(test) == 41_088
    assert store["Store"].nunique() == 1_115
    # ranges asserted inside load_all; dow consistency asserted in loaders
