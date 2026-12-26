# Sales Demand Forecasting — Rossmann Drugstores

A 42-day-ahead daily sales forecast for 856 drugstore branches, built
the way a planning team would actually use it: one forecast origin,
no peeking at the future, an uncertainty band for safety-stock
decisions, and an evaluation protocol a professor can audit line by
line. The data are the real Rossmann competition files (1,017,209
daily store records, 2013–2015); every number in this README was
produced by running the code in this repository.

## The decision this supports

Replenishment planning happens *before* the selling period: order
quantities and safety stock for the next six weeks are committed
upfront, with promotions and holiday closures known but sales not.
So the forecast origin is frozen, the whole 42-day path is predicted
at once, and the 10–90% band — not just the median — feeds the
order-up-to simulation in `reports/inventory_simulation.csv`.

## Headline results (rolling-origin, honest protocol)

Evaluated on three origins (train strictly before each origin,
forecast the next 42 days). RMSPE is the competition metric
(lower is better); baselines are frozen at the same origins.

| Origin | LightGBM (shipped) | XGBoost | Seasonal naive | Store-mean naive | Ridge (calendar) |
|---|---:|---:|---:|---:|---:|
| 2015-04-18 | 0.1297 | 0.1344 | 0.2679 | 0.3073 | 0.4169 |
| 2015-05-30 | 0.1293 | 0.1494 | 0.2415 | 0.3252 | 0.4355 |
| 2015-06-19 | 0.1217 | 0.1389 | 0.2473 | 0.3305 | 0.4533 |
| **Mean ± std** | **0.1269 ± 0.0045** | 0.1409 ± 0.0077 | 0.2523 | 0.3210 | 0.4352 |

- The shipped model beats every baseline on **every** fold.
- Raw 10–90% interval coverage on the last fold: **68.4% on the last fold (67.2–68.4% across folds)**
  (nominal 80%); per-week conformal-style expansion factors calibrated
  on that fold are stored in the artefact and applied by
  `python -m salesforecast.predict --intervals ...` (the training-time
  `reports/test_forecast_intervals.csv` keeps the raw quantiles).
- Horizon decay (mean RMSPE by week) and the full per-fold table live
  in `reports/horizon_metrics.csv` and `reports/metrics.json`.
- Inventory sketch (last fold, lead 3d / review 7d): at a stockout
  cost of 0.60 per euro of unmet demand, the
  q90 safety-stock policy is cheaper (total simulated cost 3.01M vs 3.26M, fill rate 99.92% vs 99.33%; the policies cross over at a stockout cost of ≈0.45 per unit). Costs are
  labelled placeholders — the data contain revenue, not margins;
  treat the simulation as a decision shape, not a finance costing.

**Why not the 0.112 from the original notebook?** That number came
from a shuffled random split with aggregates computed over the whole
train period — it measures interpolation, not forecasting. Under the
honest origin-frozen protocol the same model family scores
0.1269; the gap is the price of measuring the real task, and
chasing the old number back would require the leakage this project
removes. (Audit recreations: random-split 0.1119, honest last-42-days
contemporaneous-lag control 0.1250, recursive variant 0.174 on the
last fold — see `docs/MODEL_CARD.md` for why the direct scheme won.)

## Quickstart

```bash
git clone https://github.com/Behrokhsalarii/sales-demand-forecasting.git
cd sales-demand-forecasting
python -m venv .venv && source .venv/bin/activate   # Python >= 3.11
pip install -r requirements.txt
pip install -e . --no-deps        # makes `salesforecast` importable (notebook/tests)

python -m salesforecast.data --check --data-dir data/raw   # integrity + hashes
python -m salesforecast.train --data-dir data/raw --config config/config.yaml --out-dir .
python -m salesforecast.predict --output submission.csv --intervals reports/test_forecast_with_intervals.csv
pytest -q
```

Training writes `models/forecast_model.joblib` (+ `model_metadata.json`),
`submission.csv` (validated against the test contract: 41,088 rows,
closed stores exactly 0, no NaN/negative), and everything under
`reports/`. A fast smoke profile exists for CI:
`python -m salesforecast.train --profile fast --skip-tuning`.

Run the API service with `uvicorn salesforecast.api:app --port 8000`
(or `docker build -t sales-forecasting .`; CI builds and smoke-tests
the image): `GET /health`, then
`POST /forecast/store` with `{"store_id": 1, "days": [{"date": "2015-08-01", "promo": 0, "open": 1}, ...]}`.

The executed walkthrough is `notebooks/Sales_Demand_Forecasting.ipynb`
(data integrity → EDA → leakage proof → rolling-origin results →
intervals → inventory → limitations).

## Data

Rossmann Store Sales competition files; provenance, hashes, the
per-file date formats and the terms caveat are in
[`data/SOURCE.md`](data/SOURCE.md). One warning worth repeating:
`train.csv` dates are `DD/MM/YY`, `test.csv` dates are ISO — the
loaders parse each explicitly and assert weekday consistency on 100%
of rows, because the month-first guess corrupts 36.21% of train rows
(a regression test pins this).

## Method in brief

**Scheme: direct, origin-frozen.** One pooled gradient-boosting model
is trained on (origin, target-day) pairs sampled every 28 days. For a
pair with origin *T* and target *T+h*, history features (expanding
mean, 7/28-day rolling stats, same-weekday last/mean-of-4, sales at
origin) are computed as of *T* only and held fixed across the horizon;
*h* itself is a feature. Calendar, planned promo and static store
attributes of the target day are known at *T*. Serving is the same
construction with a single origin — no recursion (a recursive variant
was implemented, measured at 0.174 RMSPE on the last fold vs 0.134
direct, and discarded; compounding through lag features is the
reason), and no train/serve skew.

**Categoricals** (`Store`, `StoreType`, `Assortment`, `StateHoliday`)
go in as native categoricals — the 1,115-level store id carries real
signal and treating it as an ordered number would be a modelling
error, not a simplification. Unknown competition-opening dates become
a −1 sentinel plus an indicator (never "opened today"); Promo2 weeks
are computed from the ISO week start (`store.csv` has no start day).

**Evaluation.** Rolling origins at 2015-04-18, 2015-05-30 and
2015-06-19 (the last is the final 42 days of train). Fitting origins
and early-stopping origins both end their targets before each
evaluation origin. Hyperparameters were tuned on the first origin's
stop block only, then frozen — fold 1 is mildly optimistic, folds 2–3
are clean, and `reports/tuning.csv` shows the search. `Customers`
(present in train, absent in test) is EDA-only and never a feature.

**Uncertainty.** LightGBM quantile models at 10/50/90% trained on the
same pooled pairs; coverage and width are reported per horizon week,
and per-week conformal-style expansion factors calibrated on the last
fold widen the test intervals to the nominal 80%.

## Repository map

```
config/config.yaml            origins, horizon, params, cost assumptions
data/SOURCE.md                provenance, hashes, formats, terms
src/salesforecast/
  data.py                     explicit-format loaders + integrity asserts
  features.py                 availability contract; origin-frozen features
  evaluate.py                 RMSPE/RMSE/MAE/bias + frozen baselines
  train.py                    rolling-origin harness, tuning, final model
  predict.py                  direct forecast + submission validation + CLI
  api.py                      FastAPI service (single-store horizons)
notebooks/                    executed end-to-end walkthrough
tests/                        date regression, leakage invariance,
                              feature semantics, submission contract, smoke
reports/                      metrics.json, per-fold/horizon/coverage CSVs,
                              inventory simulation, figures
models/                       forecast_model.joblib + model_metadata.json
submission.csv                validated sample output for test.csv
```

## Reproducibility

Full protocol (tuning search + 3 folds × 2 model families + quantile
models + final refit) ran in **22.6 min** wall-clock on 2 cores; phases
run as isolated subprocesses, the largest peaking at ≈1.1 GB RSS
(training log; `reports/metrics.json` records wall-clock).
Seeds are fixed in `config.yaml`; library versions and data hashes are
pinned in `models/model_metadata.json`. Re-running the notebook
reproduces the LightGBM fold RMSPEs above to the decimals shown.

## Limitations

2015 vintage (drift since — protocol transfers, trees must be
retrained); history features frozen inside the horizon by design;
Promo2 start known to ISO-week granularity; the 1,500-round budget
was binding for the default config on the last fold (the tuned config
converged under the same budget); inventory costs are illustrative
placeholders; the API's history ends 2015-07-31 (point it at a live
POS matrix to deploy). Details: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Licence

Code MIT (see `LICENSE`). Competition data are subject to Kaggle's
terms — see `data/SOURCE.md`.
