# Freight Rate Prediction

Predicts the posted rate (total dollars) of truckloads for November-December 2025 from ten months of history. The model is LightGBM on rate per mile, validated with a time-based split and rolling monthly folds.

- Report: [`reports/report.pdf`](reports/report.pdf) (same content in [`reports/report.md`](reports/report.md))
- Predictions: [`validation_predictions.csv`](validation_predictions.csv)
- December chart inputs, filled in place: [`data/december_chart_inputs.csv`](data/december_chart_inputs.csv)
- Decision log, with the reason for every choice: [`NOTES.md`](NOTES.md)

## Task

From the starter README:

1. Train and validate a model using the training file (`data/train_test.csv`).
2. Predict every load in the validation file (`data/validation.csv`). Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in the template (`data/validation_predictions_template.csv`) and save it as `validation_predictions.csv`.
4. Predict every row in the December chart file (`data/december_chart_inputs.csv`) by filling its `predicted_rate` column.
5. Run the provided scorer, which validates both files and creates `scorer_results/candidate_december.png`.

Submission: a GitHub repository with code, dependencies and run instructions; `validation_predictions.csv`; a PDF or DOCX report covering validation, the data split and `candidate_december.png`; and a 2-3 minute Loom.

## Approach in brief

- **Target**: rate per mile, multiplied back by distance (distance and rate correlate at 0.91).
- **Cleaning**: negative weights take abs(); missing market_index gets the same-day median; prices above 2x or below 0.5x the typical rate per mile are dropped from training only and kept in every evaluation.
- **Validation**: train January-August, validate September-October. Plus four rolling monthly folds (July to October), each trained on all months before it. No early stopping anywhere. August is the key fold: `quote_signal` is unrelated to price there, just as in November-December.
- **Features**: distance, coordinates, equipment, weight, day of week, `market_index`, and smoothed lane and city average rates fit on training rows only. No month features. `quote_signal` is excluded: its link to price flips sign from month to month.
- **Drift handling**: recency weights (90-day half-life) and a one-number level correction: the median actual/predicted ratio on the last training month, predicted by a separate model trained only on the months before it.
- **Final model**: retrained on all January-October data with 200 trees, the best of 200/400/600/800/1,000 on the rolling folds (`reports/results/tree_count.csv`).

## Results

Main split (train January-August, validate September-October, 9,523 loads):

| Model | MAE all rows | RMSE all rows | MAPE all rows | MAE clean | Seen lanes (clean) | Unseen lanes (clean) |
|---|---|---|---|---|---|---|
| Baseline: lane median $/mile x distance | $144 | $643 | 6.2% | $88 | $82 | $183 |
| LightGBM + quote_signal (rejected) | $109 | $634 | 4.6% | $54 | $52 | $74 |
| **LightGBM final** | **$110** | **$634** | **4.8%** | **$54** | **$52** | **$87** |

Rolling folds, clean MAE:

| Model | Jul | Aug | Sep | Oct | Average |
|---|---|---|---|---|---|
| Baseline | $105 | $92 | $89 | $83 | $92 |
| LightGBM + quote_signal (rejected) | $39 | $102 | $62 | $54 | $64 |
| **LightGBM final** | **$72** | **$51** | **$64** | **$61** | **$62** |

"Clean" excludes the 1.5% of evaluation rows that are price outliers. The quote_signal model is the worst model in August ($102 vs the baseline's $92), the month that behaves like November-December, so it was rejected (report section 4). On loads touching cities hidden from training, the final model's clean MAE is $88 vs $178 for the baseline.

## Repository structure

```
data/               provided CSVs (official names); december_chart_inputs.csv is filled in place
src/config.py       paths, seed, split dates, thresholds
src/data.py         loading, cleaning, outlier rule, date splits
src/features.py     feature matrix and target encodings
src/baseline.py     lane-median baseline and shared metrics
src/train.py        LightGBM fitting, level correction, tree-count search, main split and folds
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
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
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
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report_pdf
```

Order matters: `src.train` writes `reports/results/tree_count.csv` and `rolling_folds.csv`, which `src.analysis` and `src.predict` read.

## Reproducing the numbers

All randomness uses seed 42 (LightGBM bagging and feature sampling) or the fixed seeds listed in `src/analysis.py` (new-city test). Every number in the report comes from one of these outputs:

| Output | Produced by | Report section |
|---|---|---|
| Data facts (row counts, missing values, new cities) | `src.explore` (printed) | 1, 2 |
| Baseline metrics | `src.baseline` (printed) | 3, 5 |
| `tree_count.csv`, `main_split.csv`, `rolling_folds.csv`, feature importance | `src.train` | 3, 5 |
| `quote_signal_regimes.csv`, `price_level_by_month.csv` | `src.analysis` | 3, 4 |
| `errors_by_*.csv`, `new_city_test.csv`, `price_ranges.csv`, `calibrated_ranges.csv` | `src.analysis` | 6 |
| Final predictions, level correction, December and sanity checks | `src.predict` (printed) | 7 |
| `scorer_results/candidate_december.png` | `score.py` | 7 |

Small differences in the last digit are possible across LightGBM or platform versions; `requirements.txt` pins the versions used.
