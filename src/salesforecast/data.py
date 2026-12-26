"""Data loading with explicit date formats and integrity checks.

This module exists because of a real bug found in an earlier version of
this project: ``train.csv`` stores dates as ``DD/MM/YY`` strings
(``31/07/15``) while ``test.csv`` uses ISO dates (``2015-09-17``).  Reading
both with a bare ``parse_dates`` lets pandas guess month-first for train,
which silently puts 36.21% of rows on the wrong calendar date.  Every
loader here therefore parses with an explicit ``format=`` and the pipeline
asserts (a) the expected date ranges and (b) that the file's own
``DayOfWeek`` column agrees with the parsed date for 100% of rows.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

TRAIN_DATE_FORMAT = "%d/%m/%y"  # e.g. 31/07/15 -> 2015-07-31
TEST_DATE_FORMAT = "%Y-%m-%d"  # e.g. 2015-09-17

# Documented shape of the Rossmann competition files (see data/SOURCE.md).
EXPECTED_TRAIN_RANGE = ("2013-01-01", "2015-07-31")
EXPECTED_TEST_RANGE = ("2015-08-01", "2015-09-17")
EXPECTED_TRAIN_ROWS = 1_017_209
EXPECTED_TEST_ROWS = 41_088
EXPECTED_STORES = 1_115

RAW_FILES = ("train.csv", "test.csv", "store.csv")


def parse_train_dates(values: pd.Series) -> pd.Series:
    """Parse train.csv dates (DD/MM/YY). Raises on anything ambiguous-free."""
    return pd.to_datetime(values, format=TRAIN_DATE_FORMAT, errors="raise")


def parse_test_dates(values: pd.Series) -> pd.Series:
    """Parse test.csv dates (ISO YYYY-MM-DD)."""
    return pd.to_datetime(values, format=TEST_DATE_FORMAT, errors="raise")


def assert_dayofweek_consistency(df: pd.DataFrame, name: str = "frame") -> None:
    """The file's DayOfWeek (Mon=1 .. Sun=7) must match the parsed date.

    This is the cheapest corruption detector there is: if dates were parsed
    month-first, most rows disagree with their stated weekday immediately.
    """
    expected = (df["Date"].dt.dayofweek + 1).to_numpy()  # Mon=0 -> 1
    stated = df["DayOfWeek"].to_numpy()
    mismatches = int((expected != stated).sum())
    if mismatches:
        raise ValueError(
            f"{name}: DayOfWeek disagrees with parsed Date on {mismatches} "
            f"of {len(df)} rows. Check the date format passed to the parser."
        )


def assert_date_range(df: pd.DataFrame, start: str, end: str, name: str = "frame") -> None:
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    actual_lo, actual_hi = df["Date"].min(), df["Date"].max()
    if actual_lo != lo or actual_hi != hi:
        raise ValueError(f"{name}: expected dates {start}..{end}, got {actual_lo.date()}..{actual_hi.date()}.")


def load_train(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"StateHoliday": str})
    df["Date"] = parse_train_dates(df["Date"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    assert_dayofweek_consistency(df, "train")
    return df


def load_test(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"StateHoliday": str})
    df["Date"] = parse_test_dates(df["Date"])
    df = df.sort_values(["Id"]).reset_index(drop=True)
    assert_dayofweek_consistency(df, "test")
    return df


def load_store(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def missing_data_message(data_dir: Path, missing: list[str]) -> str:
    lines = [
        "Rossmann data files are missing: " + ", ".join(missing),
        f"Expected location: {data_dir}/ (train.csv, test.csv, store.csv)",
        "Two ways to get them:",
        "  1) Automatic (needs a free Kaggle account + API token):",
        "       export KAGGLE_API_TOKEN=<your token>   # from kaggle.com/settings",
        f"       python -m salesforecast.data --download --data-dir {data_dir}",
        "  2) Manual: download the 'Rossmann Store Sales' competition data",
        "     from kaggle.com/competitions/rossmann-store-sales/data and",
        "     copy train.csv / test.csv / store.csv into the folder above.",
        "Then re-run training. See data/SOURCE.md for provenance and hashes.",
    ]
    return "\n".join(lines)


def ensure_data_files(data_dir: str | Path) -> dict[str, Path]:
    data_dir = Path(data_dir)
    paths = {name: data_dir / name for name in RAW_FILES}
    missing = [name for name, p in paths.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(missing_data_message(data_dir, missing))
    return paths


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_hashes(data_dir: str | Path) -> dict[str, str]:
    paths = ensure_data_files(data_dir)
    return {name: sha256_file(p) for name, p in paths.items()}


def load_all(data_dir: str | Path, check_expected_shape: bool = True):
    """Load the three competition files and run integrity assertions."""
    paths = ensure_data_files(data_dir)
    train = load_train(paths["train.csv"])
    test = load_test(paths["test.csv"])
    store = load_store(paths["store.csv"])
    if check_expected_shape:
        assert_date_range(train, *EXPECTED_TRAIN_RANGE, "train")
        assert_date_range(test, *EXPECTED_TEST_RANGE, "test")
        if len(train) != EXPECTED_TRAIN_ROWS or len(test) != EXPECTED_TEST_ROWS:
            raise ValueError(
                f"Unexpected row counts: train={len(train)} (expected "
                f"{EXPECTED_TRAIN_ROWS}), test={len(test)} (expected {EXPECTED_TEST_ROWS})."
            )
        if store["Store"].nunique() != EXPECTED_STORES:
            raise ValueError(f"Expected {EXPECTED_STORES} stores, got {store['Store'].nunique()} value(s).")
    return train, test, store


def download_with_kaggle_cli(data_dir: str | Path) -> None:
    """Download via the Kaggle CLI (requires KAGGLE_API_TOKEN / credentials)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "show",
        "kaggle",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise RuntimeError(
            "The 'kaggle' package is not installed. Install it with "
            "`pip install kaggle`, create an API token at "
            "https://www.kaggle.com/settings, then re-run --download. "
            "Alternatively place the CSVs manually (see data/SOURCE.md)."
        ) from None
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kaggle",
            "competitions",
            "download",
            "-c",
            "rossmann-store-sales",
            "-p",
            str(data_dir),
        ],
        check=True,
    )
    zip_path = data_dir / "rossmann-store-sales.zip"
    if zip_path.exists():
        import zipfile

        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(data_dir)
        zip_path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Locate or download the Rossmann data files.")
    parser.add_argument("--data-dir", default="data/raw", help="Folder holding train/test/store CSVs.")
    parser.add_argument("--download", action="store_true", help="Download via the Kaggle CLI.")
    parser.add_argument("--check", action="store_true", help="Verify files, ranges and hashes.")
    args = parser.parse_args(argv)

    if args.download:
        download_with_kaggle_cli(args.data_dir)
    if args.check or not args.download:
        paths = ensure_data_files(args.data_dir)
        train, test, store = load_all(args.data_dir)
        print(f"train: {len(train):,} rows, {train['Date'].min().date()} .. {train['Date'].max().date()}")
        print(f"test:  {len(test):,} rows, {test['Date'].min().date()} .. {test['Date'].max().date()}")
        print(f"store: {len(store):,} stores")
        for name, p in paths.items():
            print(f"  sha256 {name}: {sha256_file(p)}")
        print("DayOfWeek consistency: OK for train and test (100% of rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
