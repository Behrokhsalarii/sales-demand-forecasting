# Data provenance

## Source

The three CSVs in `data/raw/` are the files from the Kaggle competition
**Rossmann Store Sales** (historical data of the Rossmann drugstore
chain, Germany):

- Competition page: https://www.kaggle.com/competitions/rossmann-store-sales
- `train.csv` — daily sales per store, with `Customers`, `Promo`,
  holiday flags and `Open`.
- `test.csv` — the 856 stores / 48 calendar days to forecast
  (2015-08-01 .. 2015-09-17), with `Id` as the submission key.
- `store.csv` — static profile of all 1,115 stores (type, assortment,
  competition distance/opening, Promo2 programme).

## Files as used here

| file | rows | date range | sha256 |
|---|---:|---|---|
| `train.csv` | 1,017,209 | 2013-01-01 .. 2015-07-31 | `05974e8860b45e27d111489dff90a97d3e80d5d18d19a16872a4ac145e6e3f5a` |
| `test.csv` | 41,088 | 2015-08-01 .. 2015-09-17 | `e75f79972de046d88c2fd55da19df627f5ca654aaf418090d4d30c60ea7dbe26` |
| `store.csv` | 1,115 | — (static) | `41fe2904834fdda6a740515870d5c6300c0843e30d4ca29a2097d12d91c00fb2` |

Verify at any time with:

```bash
python -m salesforecast.data --check --data-dir data/raw
```

## date formats (important)

`train.csv` dates are **`DD/MM/YY` strings** (`31/07/15`); `test.csv`
dates are **ISO** (`2015-09-17`). The loaders in `src/salesforecast/data.py`
parse each file with its explicit format and assert that the file's own
`DayOfWeek` column agrees with the parsed date on 100% of rows. Parsing
train dates month-first (the pandas default guess) silently corrupts
36.21% of rows — there is a regression test for exactly this.

## Getting the data yourself

1. Automatic (free Kaggle account + API token from
   https://www.kaggle.com/settings):

   ```bash
   export KAGGLE_API_TOKEN=<your token>
   pip install kaggle
   python -m salesforecast.data --download --data-dir data/raw
   ```

2. Manual: download the competition data from the competition page and
   copy `train.csv`, `test.csv`, `store.csv` into `data/raw/`.

If files are missing, training stops with a message listing exactly what
is missing and where it belongs — it never fails with a bare
`FileNotFoundError` deep inside a notebook cell.

## Terms caveat

The CSVs are included in this repository so the project is runnable and
auditable end-to-end (coursework / portfolio use). Kaggle competition
data is subject to the competition's terms; check them before any
commercial redistribution. The code in this repository is MIT-licensed
(see `LICENSE`); that licence does not extend to the competition data.
