# Freight Rate Prediction

Predicts the posted rate (total dollars) of truckloads for November-December 2025 from ten months of history. The model is LightGBM on rate per mile, validated with a time-based split and rolling monthly folds.

- Report: [`reports/report.pdf`](reports/report.pdf) (same content in [`reports/report.md`](reports/report.md))
- Predictions: [`validation_predictions.csv`](validation_predictions.csv)
- December chart inputs, filled in place: [`december-chart-inputs.csv`](december-chart-inputs.csv)
- Decision log, with the reason for every choice: [`NOTES.md`](NOTES.md)

## Task

From the starter README:

1. Train and validate a model using the training file (`train-test.csv` in this repo).
2. Predict every load in the validation file (`validation.csv`). Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in the template (`validation-predictions-template.csv`) and save it as `validation_predictions.csv`.
4. Predict every row in the December chart file (`december-chart-inputs.csv`) by filling its `predicted_rate` column.
5. Run the provided scorer, which validates both files and creates `scorer_results/candidate_december.png`.

Submission: a GitHub repository with code, dependencies and run instructions; `validation_predictions.csv`; a PDF or DOCX report covering validation, the data split and `candidate_december.png`; and a 2-3 minute Loom.

The data files sit in the project root with hyphenated names, not in a `data/` folder as the starter README says. The commands below use the real paths.

## Approach in brief

- **Target**: rate per mile, multiplied back by distance (distance and rate correlate at 0.91).
- **Cleaning**: negative weights take abs(); missing market_index gets the same-day median; prices above 2x or below 0.5x the typical rate per mile are dropped from training only and kept in every evaluation.
- **Validation**: train January-August, validate September-October, with August used only for early stopping. Plus four rolling monthly folds (July to October), each trained on the months before it. August is the key fold: `quote_signal` is unrelated to price there, just as in November-December.
- **Features**: distance, coordinates, equipment, weight, day of week, `market_index`, and smoothed lane and city average rates fit on training rows only. No month features. `quote_signal` is excluded: its link to price flips sign from month to month.
- **Drift handling**: recency weights (90-day half-life) and a one-number level correction measured on the latest month the model did not train on.
- **Final model**: retrained on all January-October data with 468 trees (the mean best iteration across the rolling folds).

## Results

Main split (train January-August, validate September-October, 9,523 loads):

| Model | MAE all rows | RMSE all rows | MAPE all rows | MAE clean | Seen lanes (clean) | Unseen lanes (clean) |
|---|---|---|---|---|---|---|
| Baseline: lane median $/mile x distance | $144 | $643 | 6.2% | $88 | $82 | $183 |
| LightGBM + quote_signal (rejected) | $95 | $631 | 4.1% | $39 | $37 | $62 |
| **LightGBM final** | **$124** | **$637** | **5.5%** | **$68** | **$67** | **$92** |

Rolling folds, clean MAE:

| Model | Jul | Aug | Sep | Oct | Average |
|---|---|---|---|---|---|
| Baseline | $105 | $92 | $89 | $83 | $92 |
| LightGBM + quote_signal (rejected) | $34 | $115 | $30 | $50 | $57 |
| **LightGBM final** | **$52** | **$56** | **$74** | **$50** | **$58** |

"Clean" excludes the 1.5% of evaluation rows that are price outliers. The quote_signal model looks better on September-October but is the worst model in August, the month that behaves like November-December, so it was rejected (report section 4). On loads touching cities hidden from training, the final model's clean MAE is $95 vs $178 for the baseline.

## Repository structure

```
src/config.py       paths, seed, split dates, thresholds
src/data.py         loading, cleaning, outlier rule, date splits
src/features.py     feature matrix and target encodings
src/baseline.py     lane-median baseline and shared metrics
src/train.py        LightGBM fitting, level correction, main split and rolling folds
src/analysis.py     error analysis, quote_signal check, new-city test, price ranges, charts
src/predict.py      final model, validation_predictions.csv, December file, sanity checks
src/explore.py      first-look data exploration (step 1)
src/report_pdf.py   renders reports/report.md to PDF with matplotlib
reports/results/    every table the report quotes, as CSV
reports/figures/    charts used in the report
score.py            provided scorer (unchanged)
```

## Setup and run

Requires Python 3.12 (tested) and about 3 minutes in total on a laptop. Run everything from the project root.

Windows (cmd):

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m src.explore
python -m src.baseline
python -m src.train
python -m src.analysis
python -m src.predict
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
python -m src.report_pdf
```

macOS / Linux (bash):

```
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.explore
python -m src.baseline
python -m src.train
python -m src.analysis
python -m src.predict
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
python -m src.report_pdf
```

Order matters: `src.train` writes `reports/results/rolling_folds.csv`, which `src.analysis` (fold chart) and `src.predict` (tree count) read.

## Reproducing the numbers

All randomness uses seed 42 (LightGBM bagging and feature sampling) or the fixed seeds listed in `src/analysis.py` (new-city test). Every number in the report comes from one of these outputs:

| Output | Produced by | Report section |
|---|---|---|
| Data facts (row counts, missing values, new cities) | `src.explore` (printed) | 1, 2 |
| Baseline metrics | `src.baseline` (printed) | 3, 5 |
| `main_split.csv`, `rolling_folds.csv`, feature importance | `src.train` | 3, 5 |
| `quote_signal_regimes.csv`, `price_level_by_month.csv` | `src.analysis` | 3, 4 |
| `errors_by_*.csv`, `new_city_test.csv`, `price_ranges.csv` | `src.analysis` | 6 |
| Final predictions, level correction, December and sanity checks | `src.predict` (printed) | 7 |
| `scorer_results/candidate_december.png` | `score.py` | 7 |

Small differences in the last digit are possible across LightGBM or platform versions; `requirements.txt` pins the versions used.
