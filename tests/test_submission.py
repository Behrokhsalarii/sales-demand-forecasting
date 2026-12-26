"""Submission contract: ids, closed-day zeros, no NaN/negative."""

import numpy as np
import pandas as pd
import pytest

from salesforecast.predict import validate_submission


@pytest.fixture()
def test_frame():
    return pd.DataFrame(
        {
            "Id": [1, 2, 3, 4],
            "Store": [1, 1, 2, 2],
            "Open": [1, 0, 1, 1],
        }
    )


def _good(test_frame):
    return pd.DataFrame({"Id": [1, 2, 3, 4], "Sales": [100.0, 0.0, 250.0, 0.0]})


def test_valid_submission(test_frame):
    summary = validate_submission(_good(test_frame), test_frame)
    assert summary["rows"] == 4
    assert summary["closed_zero_rows"] == 1


def test_duplicate_id_rejected(test_frame):
    bad = _good(test_frame)
    bad.loc[3, "Id"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        validate_submission(bad, test_frame)


def test_missing_id_rejected(test_frame):
    bad = _good(test_frame).iloc[:3]
    with pytest.raises(ValueError, match="mismatch"):
        validate_submission(bad, test_frame)


def test_negative_and_nan_rejected(test_frame):
    bad = _good(test_frame)
    bad.loc[0, "Sales"] = -5.0
    with pytest.raises(ValueError, match="negative"):
        validate_submission(bad, test_frame)
    bad2 = _good(test_frame)
    bad2.loc[0, "Sales"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_submission(bad2, test_frame)


def test_closed_day_nonzero_rejected(test_frame):
    bad = _good(test_frame)
    bad.loc[1, "Sales"] = 10.0  # Id 2 is Open=0
    with pytest.raises(ValueError, match="closed-store"):
        validate_submission(bad, test_frame)
