"""Feature engineering with an explicit availability contract.

Scheme (documented in the README "feature-availability" table):

* **Known at the forecast origin** -- calendar, holidays, the planned
  ``Promo`` flag and ``Promo2`` interval, and static store metadata.
  These can be computed for any future date without waiting for anything.
* **Lagged actuals, frozen at the forecast origin (direct scheme)** --
  history features (rolling windows, same-weekday means, expanding mean)
  are computed as of the forecast origin ``T`` and held fixed for the
  whole horizon, with the horizon day ``h`` itself as a feature.  Training
  rows are pooled (origin, target-day) pairs built by exactly the same
  function used at serving time, so there is no train/serve skew of the
  "train with true lags, serve frozen aggregates" kind.  (An earlier
  recursive variant -- feeding predictions back as lags -- was evaluated
  during development and discarded: error compounding over 42 days made
  it materially worse; see the model card.)
* **Unavailable** -- ``Customers`` exists in train.csv but not test.csv,
  so it is used for EDA only and never enters the model.

Store-level semantics worth noting: an unknown competition opening date
becomes a -1 sentinel plus an indicator (it does *not* become "opened
today"), the median competition distance is fitted once on the static
store table, and the Promo2 "weeks since start" uses the exact start
date implied by Promo2SinceYear/Week/Day.  All membership tests are
vectorised; there is no row-wise ``apply`` in any hot path.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

STATE_HOLIDAY_MAP = {"0": 0, "a": 1, "b": 2, "c": 3}
STATE_HOLIDAY_LABELS = ["0", "a", "b", "c"]

MONTH_NAMES = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

CATEGORICAL_FEATURES = ["Store", "StoreType", "Assortment", "StateHoliday"]

HISTORY_FEATURES = [
    "ExpandingMeanOpen",
    "RollingMean7",
    "RollingMean28",
    "RollingStd28",
    "SameDowLast",
    "SameDowMean4W",
    "SalesAtOrigin",
    "Sales7DaysBeforeOrigin",
    "DaysSinceFirstObs",
    "HorizonDay",
]

STATIC_FEATURES = [
    "Year",
    "Month",
    "Day",
    "Quarter",
    "DayOfWeek",
    "WeekOfYear",
    "DayOfYear",
    "IsWeekend",
    "IsMonthStart",
    "IsMonthEnd",
    "Promo",
    "SchoolHoliday",
    "StateHoliday",
    "IsPromo2Month",
    "StoreType",
    "Assortment",
    "CompetitionDistance",
    "CompetitionDistanceMissing",
    "CompetitionOpenMonths",
    "CompetitionUnknown",
    "Promo2Active",
    "Promo2OpenWeeks",
    "Promo2WeeksUnknown",
    "Store",
]

FEATURE_COLUMNS = STATIC_FEATURES + HISTORY_FEATURES


class StorePrep:
    """Static per-store attributes, prepared once from store.csv."""

    def __init__(self, store_df: pd.DataFrame) -> None:
        store_df = store_df.sort_values("Store").reset_index(drop=True)
        self.store_ids = store_df["Store"].to_numpy()
        self.code_of = {int(s): i for i, s in enumerate(self.store_ids)}
        self.n_stores = len(self.store_ids)

        self.store_type_labels = sorted(store_df["StoreType"].dropna().unique().tolist())
        self.assortment_labels = sorted(store_df["Assortment"].dropna().unique().tolist())
        self.categories = {
            "Store": list(range(self.n_stores)),
            "StoreType": list(range(len(self.store_type_labels))),
            "Assortment": list(range(len(self.assortment_labels))),
            "StateHoliday": list(range(len(STATE_HOLIDAY_LABELS))),
        }
        type_code = {lab: i for i, lab in enumerate(self.store_type_labels)}
        assort_code = {lab: i for i, lab in enumerate(self.assortment_labels)}
        self.store_type_codes = store_df["StoreType"].map(type_code).fillna(0).to_numpy(np.int32)
        self.assortment_codes = store_df["Assortment"].map(assort_code).fillna(0).to_numpy(np.int32)

        dist = pd.to_numeric(store_df["CompetitionDistance"], errors="coerce")
        self.median_distance = float(dist.median())
        self.competition_distance = dist.fillna(self.median_distance).to_numpy(np.float32)
        self.competition_distance_missing = dist.isna().to_numpy(np.float32)

        self.comp_since_year = pd.to_numeric(store_df["CompetitionOpenSinceYear"], errors="coerce").to_numpy(np.float64)
        self.comp_since_month = pd.to_numeric(store_df["CompetitionOpenSinceMonth"], errors="coerce").to_numpy(
            np.float64
        )

        self.promo2_active = (pd.to_numeric(store_df["Promo2"], errors="coerce").fillna(0) > 0).to_numpy(np.int32)
        self.promo2_start_ordinal = np.full(self.n_stores, -1, dtype=np.int64)
        since_week = pd.to_numeric(store_df["Promo2SinceWeek"], errors="coerce").to_numpy(np.float64)
        since_year = pd.to_numeric(store_df["Promo2SinceYear"], errors="coerce").to_numpy(np.float64)
        # store.csv has no Promo2SinceDay column: the start is week-granular,
        # so we use Monday (ISO weekday 1) of Promo2SinceWeek. Documented in
        # the model card; the resulting Promo2OpenWeeks is accurate to ~1 week.
        if "Promo2SinceDay" in store_df.columns:
            since_day = pd.to_numeric(store_df["Promo2SinceDay"], errors="coerce").fillna(1).to_numpy(np.float64)
        else:
            since_day = np.ones(len(store_df), dtype=np.float64)
        for i in range(self.n_stores):
            if self.promo2_active[i] and np.isfinite(since_year[i]) and np.isfinite(since_week[i]):
                try:
                    start = date.fromisocalendar(int(since_year[i]), int(since_week[i]), int(since_day[i]))
                    self.promo2_start_ordinal[i] = start.toordinal()
                except ValueError:
                    self.promo2_start_ordinal[i] = -1

        self.promo_interval_mask = np.zeros(self.n_stores, dtype=np.int32)
        intervals = store_df["PromoInterval"].fillna("")
        for i, text in enumerate(intervals):
            mask = 0
            for token in str(text).split(","):
                token = token.strip()
                if token in MONTH_NAMES:
                    mask |= 1 << MONTH_NAMES[token]
            self.promo_interval_mask[i] = mask

    def codes_for(self, store_ids: np.ndarray) -> np.ndarray:
        codes = np.array([self.code_of.get(int(s), -1) for s in store_ids], dtype=np.int64)
        unknown = np.unique(store_ids[codes < 0])
        if len(unknown):
            raise ValueError(f"Unknown store id(s) {unknown.tolist()[:10]}: not present in store.csv.")
        return codes


class SalesHistory:
    """Store x calendar-day sales matrix plus past-only history features.

    ``sales[store, day]`` is that store's sales on that calendar day
    (0 when the store was closed or not observed).  ``open_mask`` marks
    days the store was observed open, used for the expanding mean.
    """

    def __init__(
        self,
        sales: np.ndarray,
        open_mask: np.ndarray,
        global_start: pd.Timestamp,
    ) -> None:
        self.sales = sales.astype(np.float32, copy=False)
        self.open_mask = open_mask.astype(bool, copy=False)
        self.global_start = global_start
        self.n_stores, self.n_days = self.sales.shape
        # First observed day per store (for DaysSinceFirstObs).
        observed = self.open_mask | (self.sales > 0)
        self.first_idx = np.where(
            observed.any(axis=1),
            np.argmax(observed, axis=1),
            self.n_days,
        ).astype(np.int64)
        # Padded cumulative sums over open days for the expanding mean:
        # cum[:, k] = sum of open-day sales on days < k.
        open_sales = np.where(self.open_mask, self.sales, 0.0).astype(np.float64)
        self._cum_sales = np.concatenate([np.zeros((self.n_stores, 1)), np.cumsum(open_sales, axis=1)], axis=1)
        self._cum_count = np.concatenate(
            [np.zeros((self.n_stores, 1)), np.cumsum(self.open_mask.astype(np.float64), axis=1)],
            axis=1,
        )

    @classmethod
    def from_train(
        cls,
        train: pd.DataFrame,
        prep: StorePrep,
        global_start: pd.Timestamp | None = None,
        global_end: pd.Timestamp | None = None,
    ) -> SalesHistory:
        start = global_start if global_start is not None else train["Date"].min()
        end = global_end if global_end is not None else train["Date"].max()
        day_idx = (train["Date"] - start).dt.days.to_numpy()
        codes = prep.codes_for(train["Store"].to_numpy())
        n_days = int((end - start).days) + 1
        sales = np.zeros((prep.n_stores, n_days), dtype=np.float32)
        open_mask = np.zeros((prep.n_stores, n_days), dtype=bool)
        # Each (store, day) appears at most once in train.csv.
        sales[codes, day_idx] = train["Sales"].to_numpy(np.float32)
        open_mask[codes, day_idx] = train["Open"].to_numpy() == 1
        return cls(sales, open_mask, pd.Timestamp(start))

    def day_index(self, dates: pd.Series) -> np.ndarray:
        return (pd.to_datetime(dates) - self.global_start).dt.days.to_numpy()

    def direct_features(self, codes: np.ndarray, origin_idx: int, target_day_idx: np.ndarray) -> pd.DataFrame:
        """Origin-frozen history features. Indexes only days <= origin_idx.

        For every row the history vector describes the store as of the
        origin day ``origin_idx``; ``target_day_idx`` only contributes the
        horizon offset and the target weekday (for the same-weekday
        features).  Perturbing any sales value after the origin therefore
        cannot change the output -- this is unit-tested.
        """
        T = int(origin_idx)
        if self.n_days <= T:
            raise ValueError("origin_idx beyond the end of the history matrix")
        origin_dow = int((self.global_start.dayofweek + T) % 7)  # Mon=0
        target_dow = (int(self.global_start.dayofweek) + target_day_idx.astype(np.int64)) % 7

        # Per-store frozen quantities (computed once per origin).
        counts = self._cum_count[:, T + 1]
        sums = self._cum_sales[:, T + 1]
        exp_mean = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        lo7, lo28 = max(T - 6, 0), max(T - 27, 0)
        roll7 = self.sales[:, lo7 : T + 1].mean(axis=1)
        win28 = self.sales[:, lo28 : T + 1]
        roll28 = win28.mean(axis=1)
        roll28_std = win28.std(axis=1)
        sales_at_origin = self.sales[:, T].astype(np.float64)
        sales_7_before = self.sales[:, T - 7] if T - 7 >= 0 else np.zeros(self.n_stores)
        days_since_first = np.maximum(T - self.first_idx, 0).astype(np.float64)

        # Same-weekday values as of the origin, per weekday (n_stores x 7).
        last_by_dow = np.zeros((self.n_stores, 7))
        mean4_by_dow = np.zeros((self.n_stores, 7))
        for dow in range(7):
            offset = (origin_dow - dow) % 7
            base = T - offset
            cols = [base - 7 * k for k in range(4) if base - 7 * k >= 0]
            last_by_dow[:, dow] = self.sales[:, base] if base >= 0 else 0.0
            if cols:
                mean4_by_dow[:, dow] = self.sales[:, cols].mean(axis=1)

        out = pd.DataFrame(
            {
                "ExpandingMeanOpen": exp_mean[codes].astype(np.float32),
                "RollingMean7": roll7[codes].astype(np.float32),
                "RollingMean28": roll28[codes].astype(np.float32),
                "RollingStd28": roll28_std[codes].astype(np.float32),
                "SameDowLast": last_by_dow[codes, target_dow].astype(np.float32),
                "SameDowMean4W": mean4_by_dow[codes, target_dow].astype(np.float32),
                "SalesAtOrigin": sales_at_origin[codes].astype(np.float32),
                "Sales7DaysBeforeOrigin": sales_7_before[codes].astype(np.float32),
                "DaysSinceFirstObs": days_since_first[codes].astype(np.float32),
                "HorizonDay": (target_day_idx - T).astype(np.float32),
            }
        )
        return out


def static_features(rows: pd.DataFrame, prep: StorePrep) -> pd.DataFrame:
    """Calendar / planned / store-static features (known at forecast origin)."""
    dates = pd.to_datetime(rows["Date"])
    codes = prep.codes_for(rows["Store"].to_numpy())
    year = dates.dt.year.to_numpy(np.float64)
    month = dates.dt.month.to_numpy(np.float64)
    day = dates.dt.day.to_numpy(np.float64)

    since_y = prep.comp_since_year[codes]
    since_m = prep.comp_since_month[codes]
    comp_known = np.isfinite(since_y) & np.isfinite(since_m)
    comp_months = np.where(
        comp_known,
        (year - since_y) * 12 + (month - since_m) + (day - 1) / 30.0,
        -1.0,
    )

    ordinals = dates.to_numpy(dtype="datetime64[D]").astype(np.int64) + 719163  # toordinal epoch offset
    promo2_active = prep.promo2_active[codes]
    start_ord = prep.promo2_start_ordinal[codes]
    weeks_unknown = ((promo2_active == 1) & (start_ord < 0)).astype(np.float32)
    promo2_weeks = np.where(
        (promo2_active == 1) & (start_ord >= 0),
        np.maximum((ordinals - start_ord) // 7, -1),
        -1,
    ).astype(np.float32)

    state = rows["StateHoliday"].astype(str).str.strip() if "StateHoliday" in rows else pd.Series(["0"] * len(rows))
    state_codes = state.map(lambda v: STATE_HOLIDAY_MAP.get(v, 0)).to_numpy(np.int32)

    month_int = month.astype(np.int64)
    is_promo2_month = ((prep.promo_interval_mask[codes] >> month_int) & 1).astype(np.float32)

    out = pd.DataFrame(
        {
            "Year": year.astype(np.float32),
            "Month": month.astype(np.float32),
            "Day": day.astype(np.float32),
            "Quarter": dates.dt.quarter.to_numpy(np.float32),
            "DayOfWeek": (dates.dt.dayofweek + 1).to_numpy(np.float32),
            "WeekOfYear": dates.dt.isocalendar().week.to_numpy(np.float32),
            "DayOfYear": dates.dt.dayofyear.to_numpy(np.float32),
            "IsWeekend": (dates.dt.dayofweek >= 5).to_numpy(np.float32),
            "IsMonthStart": dates.dt.is_month_start.to_numpy(np.float32),
            "IsMonthEnd": dates.dt.is_month_end.to_numpy(np.float32),
            "Promo": pd.to_numeric(rows["Promo"], errors="coerce").fillna(0).to_numpy(np.float32)
            if "Promo" in rows
            else np.zeros(len(rows), np.float32),
            "SchoolHoliday": pd.to_numeric(rows["SchoolHoliday"], errors="coerce").fillna(0).to_numpy(np.float32)
            if "SchoolHoliday" in rows
            else np.zeros(len(rows), np.float32),
            "StateHoliday": state_codes,
            "IsPromo2Month": is_promo2_month,
            "StoreType": prep.store_type_codes[codes],
            "Assortment": prep.assortment_codes[codes],
            "CompetitionDistance": prep.competition_distance[codes],
            "CompetitionDistanceMissing": prep.competition_distance_missing[codes],
            "CompetitionOpenMonths": comp_months.astype(np.float32),
            "CompetitionUnknown": (~comp_known).astype(np.float32),
            "Promo2Active": promo2_active.astype(np.float32),
            "Promo2OpenWeeks": promo2_weeks,
            "Promo2WeeksUnknown": weeks_unknown,
            "Store": codes.astype(np.int32),
        }
    )
    return out


def build_features(rows: pd.DataFrame, prep: StorePrep, history: SalesHistory) -> pd.DataFrame:
    """Full feature frame (static + past-only history) in FEATURE_COLUMNS order."""
    static = static_features(rows, prep)
    codes = prep.codes_for(rows["Store"].to_numpy())
    day_idx = history.day_index(rows["Date"])
    hist = history.history_features(codes, day_idx)
    frame = pd.concat([static.reset_index(drop=True), hist.reset_index(drop=True)], axis=1)
    return frame[FEATURE_COLUMNS]


def build_direct_features(rows: pd.DataFrame, prep: StorePrep, history: SalesHistory, origin_idx: int) -> pd.DataFrame:
    """Features for target ``rows`` forecast from ``origin_idx`` (direct scheme).

    Static/calendar features come from each target row itself (known at the
    origin); history features are frozen at the origin.  ``history`` may
    contain days after the origin in the matrix, but the direct feature
    computation never indexes them.
    """
    static = static_features(rows, prep)
    codes = prep.codes_for(rows["Store"].to_numpy())
    day_idx = history.day_index(rows["Date"])
    hist = history.direct_features(codes, origin_idx, day_idx)
    frame = pd.concat([static.reset_index(drop=True), hist.reset_index(drop=True)], axis=1)
    return frame[FEATURE_COLUMNS]


def to_model_frame(frame: pd.DataFrame, prep: StorePrep) -> pd.DataFrame:
    """Cast categorical columns to pandas category dtype for native handling."""
    out = frame.copy()
    for col in CATEGORICAL_FEATURES:
        cats = prep.categories[col]
        out[col] = pd.Categorical(out[col].astype(int), categories=cats)
    return out
