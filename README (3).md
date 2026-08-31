# Sales & Demand Forecasting — Rossmann Store Sales

A production-style time series forecasting pipeline for retail demand prediction, built on the **Rossmann Store Sales** dataset — one of the most widely referenced benchmarks in retail sales forecasting research. The notebook covers the full workflow from raw data ingestion to a submission-ready forecast, using LightGBM with extensive calendar, promotional, and store-level feature engineering.

## Overview

Rossmann operates over 3,000 drug stores across 7 European countries. This project forecasts daily sales for 1,115 Rossmann stores in Germany, six weeks in advance, accounting for:

- Promotions (single-day `Promo` and recurring `Promo2`)
- School and state holidays
- Competitor store distance and opening date
- Store type and product assortment
- Seasonality (day of week, month, year)

## Dataset

| File | Description |
|---|---|
| `train.csv` | Historical daily sales per store (Jan 2013 – Jul 2015) |
| `test.csv` | Forecast horizon for submission (Aug – Sep 2015) |
| `store.csv` | Store metadata (type, assortment, competition, promo2) |

Download the three files and place them in a local `data/` directory before running the notebook.

## Project Structure

```
.
├── Sales_Demand_Forecasting.ipynb   # Main notebook
├── data/                             # Raw Kaggle CSVs (not included)
│   ├── train.csv
│   ├── test.csv
│   └── store.csv
├── submission.csv                    # Generated forecast output
└── README.md
```

## Pipeline

1. **Data Ingestion** — merge `train`/`test` with `store` metadata
2. **Exploratory Data Analysis** — sales trends, store type distribution, promo impact
3. **Feature Engineering**
   - Calendar features (week of year, day of year, month start/end, weekend)
   - Competition exposure (`CompetitionOpenMonths`, distance imputation)
   - Promo2 exposure (`Promo2OpenWeeks`, active promo interval flag)
   - Store-level target aggregates (mean, median, std of historical sales)
4. **Preprocessing** — categorical encoding, log-transform of target
5. **Modeling** — gradient-boosted trees via **LightGBM**, early stopping on a held-out validation split
6. **Evaluation** — RMSPE (competition metric), RMSE, MAE
7. **Feature Importance** — gain-based ranking
8. **Forecast Visualization** — actual vs. predicted scatter and per-store time series
9. **Submission** — Kaggle-format `submission.csv`

## Requirements

Python >= 3.9, dependencies listed in `requirements.txt`.

Install with:

```bash
pip install -r requirements.txt
```

## Usage

```bash
jupyter notebook Sales_Demand_Forecasting.ipynb
```

Run all cells top to bottom. The final cell writes `submission.csv` in the format required by the Kaggle competition (`Id`, `Sales`).

## Results

| Metric | Validation Score |
|---|---|
| RMSPE | reported at runtime |
| RMSE | reported at runtime |
| MAE | reported at runtime |

Exact scores depend on the random seed and the local train/validation split; see the notebook's Evaluation section for the run-specific values.

## Next Steps

- Entity embeddings for high-cardinality categorical features (`Store`, `StoreType`)
- Walk-forward / rolling-origin cross-validation for a more realistic time series evaluation
- Ensembling with Prophet or a temporal fusion transformer for longer forecast horizons
- Hyperparameter tuning via Optuna

## License

This project is released under the MIT License. The Rossmann Store Sales dataset is subject to Kaggle's competition terms.
