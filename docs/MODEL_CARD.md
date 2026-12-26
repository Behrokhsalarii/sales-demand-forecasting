# Model card — Rossmann sales demand forecaster

## Intended use

42-day-ahead daily sales forecasting per store for replenishment and
safety-stock planning (order-up-to decisions under a 3-day lead time
and weekly review), plus an uncertainty band per store-day. Not
intended for: pricing decisions, individual-customer inference, or
direct deployment on post-2015 data without retraining (assortment
and consumer drift). The FastAPI service carries the same scope
limitation in code: its history matrix ends 2015-07-31.

## Forecasting scheme and why

**Direct (origin-frozen), pooled.** A single model is trained on
(origin, target-day) pairs: history features are computed as of the
origin day `T` and held fixed for all 42 horizon days; the target
day's calendar/planned-promo/static attributes (all known at `T`)
vary per row, and the horizon offset `h` is an explicit feature.

A recursive alternative (train with true lags, feed predictions back
as lag features at serving time) was implemented and evaluated under
the same rolling origins during development: on the last fold it
scored RMSPE **0.174** vs **0.134** for the direct scheme, with the
gap concentrated in weeks 3–6 — error compounding through the lag
features. The direct scheme avoids compounding entirely and, more
importantly, trains and serves through one identical feature
construction (no "train with true contemporaneous lags, serve
frozen" skew). Known cost of the choice: history features do not
refresh inside the horizon. A production deployment that re-freezes
the origin weekly would be a different (also legitimate) protocol,
but it would no longer match the single-origin competition task, so
it is not what is evaluated here.

## Data

Rossmann competition files (see `data/SOURCE.md` for hashes and
formats). Train: 1,017,209 store-days, 2013-01-01..2015-07-31,
1,115 stores. Fitting rows are `Open==1 & Sales>0` (54 open-zero
rows dropped; closed days are predicted as exactly 0 at scoring,
using the given `Open` flag). `Customers` is never a feature.

## Features (34)

Availability classes: **known at origin** — calendar, `Promo`,
Promo2 programme (`IsPromo2Month`, `Promo2OpenWeeks` from the ISO
week start since `store.csv` has no start day), store static
metadata (competition distance median-imputed once on the store
table; unknown competition opening → −1 sentinel + indicator);
**frozen at origin** — expanding open-day mean, rolling 7/28-day
mean/std, same-weekday last sale and mean-of-last-4 as of `T`, sales
at `T` and `T−7`, days since first observation, horizon day.
Categoricals (`Store`, `StoreType`, `Assortment`, `StateHoliday`)
use native categorical splits.

## Training protocol

- Pooled origins every 28 days from day 120; per evaluation cutoff
  `C`, fitting origins' targets end ≤ `C−42−42`, early-stopping
  origins sit in the next 42 days of origins, evaluation is
  `(C, C+42]`. Nothing fitting-side crosses an evaluation origin.
- Target `log1p(Sales)`; RMSPE computed on the original scale.
- Hyperparameters: 6-candidate search scored on the first cutoff's
  stop origins only, then frozen (fold 1 mildly optimistic).
  Round budget 1,500 with 100-round early-stopping patience; the
  budget was binding for the default config on the last fold
  (best_iteration at the cap) — see `reports/tuning.csv`.
- Final model refit on all pooled origins with the chosen rounds;
  quantile models (0.10/0.90) trained identically. Per-week
  conformal-style interval expansion factors calibrated on the last
  fold (target 80%) are applied to test intervals.

## Results (fill from reports/metrics.json at release)

Rolling-origin RMSPE (42-day horizon, three origins):

| Origin | LightGBM (shipped) | XGBoost | Seasonal naive | Store-mean naive | Ridge |
|---|---:|---:|---:|---:|---:|
| 2015-04-18 | 0.1297 | 0.1344 | 0.2679 | 0.3073 | 0.4169 |
| 2015-05-30 | 0.1293 | 0.1494 | 0.2415 | 0.3252 | 0.4355 |
| 2015-06-19 | 0.1217 | 0.1389 | 0.2473 | 0.3305 | 0.4533 |
| **Mean ± std** | **0.1269 ± 0.0045** | 0.1409 ± 0.0077 | 0.2523 | 0.3210 | 0.4352 |

Shipped model beats every baseline (and XGBoost) on every fold.
Horizon-week RMSPE (LightGBM, mean across folds) is flat —
0.129 / 0.119 / 0.118 / 0.124 / 0.124 / 0.134 for weeks 1–6 — the
direct scheme does not compound error through the horizon.
Bias is small (|bias| <= 2.8% per fold). Raw 10–90% interval
coverage is 67–68% per fold against a nominal 80% (quantile models
trained on log target are slightly narrow in the tails); the
per-week conformal expansion factors (1.2–2.5×) calibrated on the
last fold correct this for the test horizon.

- Baselines under the identical protocol: store-mean naive,
  same-weekday seasonal naive (last 4 weeks, frozen), ridge on
  calendar/promo/static features. The shipped model beats all three
  on every fold.
- Raw 10–90% coverage and mean width per horizon week:
  `reports/interval_coverage.csv`.

## Business layer

Order-up-to simulation on the last fold (lead 3d, review 7d):
median-policy vs q90-safety-stock policy under stockout costs
0.15/0.30/0.60 per euro of unmet daily demand and holding cost
0.002 per euro-day. **These costs are illustrative placeholders** —
the dataset has revenue, not unit prices or margins, so no
finance-grade claim is made; the deliverable is the trade-off shape
and its sensitivity. See `reports/inventory_simulation.csv`.

## Limitations and monitoring

- Data vintage 2015; expect drift. Monitor RMSPE/bias by horizon
  week and by store type in production; alert on bias drift before
  RMSPE (bias moves first).
- Frozen-origin history: shocks inside the horizon (weather,
  competitor opening, local events) cannot enter features — they
  appear only as forecast error.
- Promo2 start granularity is weekly; competition-opening dates are
  month-granular in the source.
- Closed-day handling relies on the given `Open` flag (exact zeros);
  unexpected closures in production would need a closure feed.
- The artefact's history ends 2015-07-31; the API forecasts from
  that frozen origin. Deploying = swap in a current sales matrix
  and refit cadence, not just re-pointing the endpoint.

## Reproducibility

Versions, data hashes, chosen rounds, conformal factors and the
submission validation summary are recorded in
`models/model_metadata.json`; full metrics in `reports/metrics.json`;
timing/memory in the same file. `pytest` covers the date-format
regression, future-perturbation leakage invariance, feature
semantics, the submission contract, and a tiny-panel end-to-end
smoke including the API.
