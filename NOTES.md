# NOTES: decision log

Each entry: what I found or decided, and why.

## Step 1: Exploration (src/explore.py)

### What the assessment asks (one-page PDF + README + score.py)
- Target column in `train_test.csv` is **`posted_rate`** (total $ per load). The output column is `predicted_rate`.
- The split and validation method are **my choice**. The report must explain them and include `candidate_december.png`.
- **The scoring metric is not disclosed.** score.py only checks file formats and draws the December chart. It says "Final validation metrics are calculated by Spotter after submission". So I will report MAE (main metric, in dollars), RMSE and MAPE, so the model holds up whatever metric they use.
- The Loom must cover: EDA findings, data-quality issues and fixes, model choice, split/validation, and a code walkthrough. **Camera on.**
- Format rules: `load_id,predicted_rate` in that order, 12,000 rows, IDs TE-000001..TE-012000, all values > 0. The December file keeps all 7 columns, 31 days, fixed lane, and all values > 0.

### Data facts
- Train: 48,000 rows, **2025-01-01 to 2025-10-31**. Validation: 12,000 rows, **2025-11-01 to 2025-12-31**. Validation comes strictly **after** train in time, so this is a forecasting problem and a random split would be misleading.
- About 4,800 rows per month, spread evenly. Template IDs match validation IDs in the same order.
- Features: pickup/delivery city plus lat/lon (one fixed coordinate per city), distance, equipment (Dry Van / Reefer / Flatbed), weight, date, market_index, quote_signal.
- `posted_rate` correlates 0.91 with distance, so rate per mile (RPM, median about $2.15) is the natural thing to model. By equipment: Reefer > Flatbed > Dry Van.

### Data-quality issues found
1. **Missing values**: weight 300 train / 165 val; market_index 374 train / 249 val.
2. **Negative weights**: 292 train / 145 val, values from -47,500 upward. Their RPM matches normal rows, so these look like sign errors. Plan: take abs().
3. **Weight capped** at 47,500 (1,204 rows) and a floor cluster at 5,000. Leave as is: trees handle caps fine.
4. **Target outliers**: about 300 rows at 2 to 5.7x their lane+equipment median, and about 330 rows at 0.17 to 0.5x. That's about 1.3% of rows, clearly data errors (for example, $14/mile on a 315-mile lane). Plan: exclude them from **training** only, and keep them in **validation scoring** so the reported error stays honest.
5. **Distance anomalies**: 111 train rows where road distance is more than 1.6x the straight-line distance (e.g. New Orleans→Shreveport listed as 70 mi, ratio 9.6). Most are short lanes where a ratio near 1.7 is plausible. A few look wrong, for example a floor value of 70.0 mi. Plan: flag them, don't drop.
6. **Cold start**: 8 cities appear only in validation (Charlotte, Chicago, Jackson, Norfolk, San Diego, Laredo, Allentown, Knoxville). 1,447 validation rows (12%) touch a new city, so a lane-average lookup can't price them. The model needs city-independent features: distance, lat/lon, equipment, market.

### Market / time
- market_index moves with the market (0.93 in Jan, peak 1.30 in May, 0.89 in Sep). The daily mean market_index correlates 0.64 with daily RPM. Within a lane, market_index correlates 0.42 with relative RPM, so it's the strongest time signal.
- **Distribution shift**: validation market_index averages 0.92 to 0.94 (range 0.72 to 1.10), at the soft end of what train saw.
- quote_signal shows almost no correlation with RPM (0.05 to 0.08). It may be noise. I'll test it in the model, not assume.
- Day-of-week effect is small (±1.5%).

### December chart caveat (important)
`december_chart_inputs.csv` has **no** lat/lon, market_index or quote_signal columns. The model must still predict it. Options: look up lat/lon from the city table, and use the **daily mean market_index from validation.csv** for each December date (it covers every December day). Decide in step 4.

---

## Step 2: Data pipeline (src/config.py + src/data.py)

### File layout
- CSVs live in the project root (not `data/`), with hyphens: `train-test.csv`, `validation.csv`, `december-chart-inputs.csv`. `src/config.py` has the correct paths; `src/explore.py` from Step 1 uses hardcoded `data/train_test.csv` (wrong) but is not modified.

### Cleaning decisions

**Negative weights → abs()**: 292 train rows have negative weights. RPM on those rows matches normal rows, so these are sign-flip entry errors, not impossible loads. `abs()` preserves the row without distorting any distribution.

**Missing imputation**: weight filled with global median (~27k lb); market_index filled with per-month median then global fallback. Per-month is used so the seasonal shape (Jan low, May peak) is not averaged away. Missing rate is <1% so the choice has minimal effect on results.

**Distance anomaly → flag, don't drop**: 111 rows where road distance / straight-line distance > 1.6×. Flagged with `dist_anomaly` bool. Dropping would remove real lanes; the flag lets a gradient-boosting model learn a correction.

**Target outliers → drop from training only**: rows where `posted_rate / lane+equipment median` is outside [0.5, 2.0] are dropped from Jan-Aug training. 486 rows removed (1.3%). These are almost certainly data-entry errors. They are **kept** in Sep-Oct validation so MAE/RMSE/MAPE reflect real-world noise.

**Split before dropping outliers**: `apply_base_cleaning()` runs on the full raw dataset first (imputation uses all available rows, which is acceptable since missing rate is tiny). The Jan-Aug / Sep-Oct split happens next, then `drop_target_outliers()` is called on the Jan-Aug slice only. This ensures lane medians for outlier detection are computed from Jan-Aug data only.

---

## Step 3: Baseline (src/baseline.py)

### Design
Predict `rate = median_RPM(lane, equipment) × distance`. Rate-per-mile removes the distance effect so medians are comparable across different-length lanes—like quoting per gallon instead of total fuel cost. For lanes not seen in Jan-Aug training, fall back to the equipment-level median RPM.

### Why this baseline
It exploits the strongest signal in the data (ρ=0.91, distance→rate) with no ML. Any model that cannot clearly beat this is not adding value.

### Results on Sep-Oct hold-out

Outlier rows in validation: 167 total (1.8%). 158 on seen lanes, 9 on unseen lanes (expected—94% of rows are on seen lanes). These rows have an actual rate more than 2× or less than 0.5× the training baseline prediction, so the baseline cannot predict them well by construction.

**Headline (outliers included — honest, production-realistic):**

| Subset | n | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Overall | 9,523 | $154 | $695 | 6.8% |
| Seen lanes | 8,946 | $150 | $704 | 6.5% |
| Unseen lanes (fallback) | 577 | $225 | $547 | 10.4% |

**Clean (outlier rows excluded — shows baseline quality on normal loads):**

| Subset | n | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Overall | 9,356 | $89 | $138 | 3.7% |
| Seen lanes | 8,788 | $82 | $125 | 3.5% |
| Unseen lanes (fallback) | 568 | $184 | $273 | 8.3% |

**Why RMSE seen > RMSE unseen in the headline table (corrected):**
This is entirely driven by the 158 outlier rows on seen lanes. Those rows have actuals that are 2×+ or 0.5×– the training median; the baseline predicts them normally and the errors are enormous. 9 unseen-lane outlier rows don't have enough weight to do the same. Once outliers are removed, seen RMSE ($125) is *below* unseen RMSE ($273)—the expected order. The original note claiming "lane medians noisy for sparse lanes" was wrong.

Unseen-lane rows = 6.1% of the Sep-Oct split (comparable to the 12% new-city rate expected in Nov-Dec validation).

**Loom talking point**: "The baseline predicts normal loads to within 3.5% on average—that's already pretty good. The headline MAPE of 6.8% is driven by 1.8% outlier rows in validation that the baseline can't handle. LightGBM adds market timing, generalises to new cities, and should reduce both the normal-load error and sensitivity to outliers."

---

## Step 4: LightGBM + features (src/features.py + src/train.py)

### Python environment
Run from project root: `python -m src.train`

### Feature decisions

| Feature | Known at quote time? | Notes |
|---|---|---|
| distance | YES | Fixed input |
| log_distance | YES | Compresses the right skew of the distance distribution |
| weight | YES | Shipper declares weight before quote |
| pickup/delivery lat/lon | YES | City is known at quote time |
| straight_line_dist | YES | Derived from lat/lon |
| dist_ratio (road/straight) | YES | Flags geographic routing complexity |
| dist_anomaly | YES | Derived from known inputs |
| equipment_code | YES | Shipper specifies equipment |
| day_of_week | YES | Quote date is known |
| market_index | YES | Real-time market signal in every row |
| quote_signal | YES | Market signal in every row |
| lane_rpm_enc | YES | Smoothed historical RPM from past training loads only |
| pickup_rpm_enc | YES | Same |
| delivery_rpm_enc | YES | Same |

**Excluded: month and day_of_year.** Nov-Dec never appear in training, so trees cannot interpolate seasonal effects for those values. market_index is the time signal — it was observed across all training months and the model learns: high market_index → higher rate. This avoids extrapolation into unseen calendar positions.

**Target encoding smoothing:** `smoothed = (k × group_mean + 10 × fallback) / (k + 10)`. Alpha=10 means a lane needs ~10 observations before its own mean is trusted more than the fallback (equipment mean for lanes, global mean for cities). This prevents 1-2 observation lanes from biasing predictions.

**Lane encoding uses equipment mean as fallback; city encodings use global mean.** Equipment type is a primary rate driver so it's the right reference for lane-level imputation. City effects are orthogonal to equipment, so global mean is the right reference there.

**Imputation note:** target encodings are computed from Jan-Aug training data only. Aug rows are used both in encodings and in early-stopping monitoring — a small approximation that rolling-fold CV (step 5) will eliminate.

### Early stopping split
Jan-Jul (33,297 rows) → LightGBM gradient updates. Aug (4,694 rows) → early stopping monitor. Sep-Oct → evaluation only. This keeps Sep-Oct entirely out of model selection.

### Target comparison

Trained two variants: (a) predict RPM then × distance, (b) predict log(rate) then exp.

RPM target directly models the linear rate structure (rate ∝ distance × RPM). Log target is equivalent to modeling multiplicative errors, which is less appropriate here because RPM variability is roughly constant across distance levels.

### quote_signal finding
Step 1 showed quote_signal has near-zero linear correlation with RPM (0.05–0.08). Despite this, it is the second most important feature (11.8% gain) and removing it costs $35 MAE. The model is using it in non-linear interactions — likely as a fine-grained market timing signal within lanes that market_index alone doesn't capture. KEEP.

Without quote_signal, the log_rate model ($172) is worse than the baseline ($154). This confirms: without market timing signals, LightGBM cannot improve on the lane-median baseline in a soft market shift period (Sep-Oct market_index ~0.90 vs Jan-Aug average ~1.05).

### Results on Sep-Oct hold-out

**Comparison table (best model per row):**

| Model | MAE (all) | RMSE (all) | MAPE (all) | MAE (clean) |
|---|---|---|---|---|
| Baseline (lane median RPM) | $154 | $695 | 6.8% | $89 |
| **LightGBM rpm + qs** | **$116** | **$680** | **5.2%** | **$51** |
| LightGBM rpm (no qs) | $151 | $678 | 6.8% | $88 |
| LightGBM log_rate + qs | $142 | $650 | 6.0% | $83 |
| LightGBM log_rate (no qs) | $172 | $663 | 7.1% | $112 |

**Best model (rpm + quote_signal) — full breakdown:**

Headline (all rows):
| Subset | n | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Overall | 9,523 | $116 | $680 | 5.2% |
| Seen lanes | 8,946 | $116 | $690 | 5.1% |
| Unseen lanes | 577 | $119 | $501 | 5.5% |

Clean (outlier rows excluded):
| Subset | n | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Overall | 9,356 | $51 | $83 | 2.2% |
| Seen lanes | 8,788 | $50 | $79 | 2.2% |
| Unseen lanes | 568 | $75 | $133 | 3.1% |

Unseen-lane gap narrows: MAE $75 vs $50 (clean), vs baseline gap $184 vs $82. LightGBM generalises to unseen lanes far better than the median fallback.

### Top 10 feature importances (gain)

| Rank | Feature | Gain | % |
|---|---|---|---|
| 1 | lane_rpm_enc | 17,651 | 55.2% |
| 2 | quote_signal | 3,762 | 11.8% |
| 3 | straight_line_dist | 3,619 | 11.3% |
| 4 | distance | 3,617 | 11.3% |
| 5 | log_distance | 666 | 2.1% |
| 6 | dist_ratio | 635 | 2.0% |
| 7 | market_index | 476 | 1.5% |
| 8 | equipment_code | 465 | 1.5% |
| 9 | delivery_lon | 300 | 0.9% |
| 10 | weight | 238 | 0.7% |

lane_rpm_enc dominates (55%) — the model is essentially refining the lane-level price signal. Distance features (distance + straight_line_dist + log_distance + dist_ratio) together are ~27%. quote_signal and market_index together are ~13%.

**Step 4 finding was wrong — see Step 5 correction below.**

---

## Step 5: The quote_signal trap (src/analysis.py)

### The regime pattern (verified)

corr(quote_signal, lane+equip median RPM from training), per month:

| Month | Corr | Regime |
|---|---|---|
| Jan | +0.714 | copy |
| Feb | +0.758 | copy |
| Mar | +0.771 | copy |
| Apr | −0.711 | inverted |
| May | −0.644 | inverted |
| Jun | +0.870 | copy |
| Jul | −0.831 | inverted |
| **Aug** | **−0.028** | **unrelated** |
| Sep | +0.606 | copy |
| Oct | −0.631 | inverted |
| **Nov** | **+0.001** | **unrelated** |
| **Dec** | **+0.003** | **unrelated** |

The pattern: odd months tend to be "copy" (qs ≈ lane price signal), even months tend to be "inverted". **August, November, and December are all "unrelated"** — quote_signal is pure noise. The Sep-Oct validation window contained Sep (copy) which inflated the LGBM+qs numbers.

### Why the Step 4 "linear correlation was misleading" explanation was wrong

Step 4 said: "the low linear correlation (0.05-0.08) is misleading; the tree finds complex non-linear interactions." This was backwards. The near-zero marginal correlation across all months is correct; it arises because the strong positives (copy months) and strong negatives (inverted months) cancel. The tree wasn't finding deep non-linear structure — it was learning a simple per-month rule ("high qs → high rate in Sep, high qs → low rate in Oct") that works in-sample but breaks for Nov-Dec, which are unrelated.

quote_signal is a **non-stationary / regime-dependent feature**: it is present in the Nov-Dec file, but its relationship to price changes by month (+0.75 in copy months, −0.75 in inverted months, ≈0 in Aug/Nov/Dec). This is distinct from target leakage: the signal is real and observable at quote time, but its month-varying relationship means the model's learned rules are not portable to Nov-Dec. The Sep $51 MAE looked like success but was actually the model exploiting a June-Sep copy-month pattern that does not hold in November.

### Per-month MAE table (smoking gun)

| Model | Aug (regime) all | Aug clean | Sep (copy) all | Sep clean | Oct (inverted) all | Oct clean |
|---|---|---|---|---|---|---|
| Baseline | $184 | $97 | $152 | $90 | $156 | $88 |
| **LGBM + qs** | **$187** | **$113** | **$102** | **$40** | **$130** | **$63** |
| **LGBM no qs** | **$145** | **$69** | **$153** | **$93** | **$149** | **$83** |

**Decision: DROP quote_signal.** In Aug (the Nov-Dec proxy), LGBM+qs is *worse* than baseline, while LGBM no qs *beats* baseline ($69 clean vs $97). The Sep "win" of $40 for qs is not repeatable in Nov-Dec.

### Validation design: Aug as a regime-check fold

The Jan-Aug / Sep-Oct split remains the main split. Aug is additionally used as a **regime-check fold**: train Jan-Jun, early-stop Jul, evaluate Aug. Since Aug matches the Nov-Dec quote_signal regime (correlation ≈ 0), Aug performance is the best available proxy for submission quality.

### Rolling-fold evaluation (src/analysis.py)

Four folds with rolling training windows: each fold trains on all earlier months, early-stops on the previous month, evaluates on the target month.

| Fold | Gradient train | ES | Eval | Aug-regime? |
|------|---------------|-----|------|-------------|
| Jul | Jan-May | Jun | Jul | No |
| Aug | Jan-Jun | Jul | Aug | **Yes** |
| Sep | Jan-Jul | Aug | Sep | No (copy) |
| Oct | Jan-Aug | Sep | Oct | No (inverted) |

**MAE (clean rows) per fold:**

| Model | Jul | Aug | Sep | Oct | Average |
|-------|-----|-----|-----|-----|---------|
| Baseline | $115 | $97 | $93 | $87 | $98 |
| LGBM no-qs | **$56** | **$70** | $92 | **$68** | **$72** |
| Blend | $70 | **$70** | **$87** | $72 | $75 |
| Mkt-adj baseline | $230 | $292 | $521 | $358 | $350 |
| Mkt-adj blend | $97 | $142 | $261 | $202 | $175 |

**Key results:**
- Aug (Nov-Dec proxy): LGBM no-qs = Blend = **$70** (tied), both beat baseline $97 (−28%)
- Average across all 4 folds: LGBM **$72** vs Blend **$75** → LGBM wins

### Market-adjusted baseline: does not work

Hypothesis: lane RPM was estimated when market_index ≈ 1.13 (Jan-Jun mean); Aug market_index ≈ 0.98; multiply baseline by 0.98/1.13 = 0.867 to adjust.

Result: MAE_clean jumps from $97 to $292 on Aug. The adjustment is catastrophically bad.

Why: freight rates at the lane level are not proportional to market_index. The index is a macro signal; actual lane prices vary by distance, commodity, carrier availability. A 13% market index drop does not translate to 13% lower rates. The baseline's lane medians already incorporate historical market conditions implicitly; applying an explicit multiplier adds systematic bias without benefit.

Market index shift per fold: Jul +9% (market rose), Aug −13%, Sep −22%, Oct −15%. The adjustments would go in different directions and magnitudes that do not match actual rate movements.

### Final model decision: LGBM no-qs

| Criterion | LGBM no-qs | Blend | Decision |
|-----------|-----------|-------|---------|
| Aug (Nov-Dec proxy) | $70 | $70 | Tied |
| 4-fold average | **$72** | $75 | LGBM wins |
| Complexity | Simpler | +blend routing | LGBM wins |

**LGBM no-qs is the final model.** The blend only beats LGBM on Sep ($87 vs $92), which is the copy month most unlike Nov-Dec. On Aug (the best proxy), they are equal. The simpler model wins.

**Loom talking point**: "I found that quote_signal looks like a 25%-better model in validation — but only because September happened to be a month where it's a near-copy of the lane price index: a non-stationary feature whose relationship to rates changes every month. When I test on August specifically — which has the same regime as November and December — dropping quote_signal beats the baseline, while keeping it makes things worse. The final model is pure LightGBM without quote_signal, trained on all Jan-Oct data."

### Why the market-adjusted baseline failed

Hypothesis: if market_index dropped 13% from the Jan-Jun training mean (1.13) to Aug (0.98), scale the baseline predictions down by 0.98/1.13 = 0.87 to reflect the softer market. Result: clean MAE jumped from $97 to $292 on Aug.

Root cause: freight rates at the lane level are **not proportional to market_index**. The real effect is roughly 20% index change → 2–4% rate change — an order of magnitude smaller than the 1:1 assumption. Lane medians already embed historical market conditions implicitly; an explicit multiplier piles systematic bias on top. LightGBM learns the softer, non-linear relationship from data without an explicit formula — which is exactly why it beats the adjusted baseline.

---

## Step 5: Error analysis (src/analysis.py) - SUPERSEDED by "Step 5 revised" below

The numbers in this section came from the unweighted model and are kept only as history.

### Leakage audit

Every feature the final model uses is known at the moment a load is quoted. No future prices are involved.

| Feature | Available at quote time? | How it is computed | Leakage risk |
|---------|--------------------------|-------------------|--------------|
| distance | YES | Provided on the load tender | None |
| log_distance | YES | log(distance) | None |
| weight | YES | Shipper declares weight before quoting | None |
| pickup_lat, pickup_lon | YES | Static city geocode table | None |
| delivery_lat, delivery_lon | YES | Static city geocode table | None |
| straight_line_dist | YES | Haversine from lat/lon | None |
| dist_ratio | YES | distance / straight_line_dist | None |
| dist_anomaly | YES | dist_ratio > 1.6 flag | None |
| equipment_code | YES | Equipment type on load tender | None |
| day_of_week | YES | Derived from load pickup date | None |
| market_index | YES | External index value included in every row | None |
| lane_rpm_enc | YES | Smoothed median RPM for (lane, equipment) — computed from training rows only via `compute_target_encodings(train)` | None; validation rows only do lookups |
| pickup_rpm_enc | YES | Smoothed median RPM for pickup city — same | None |
| delivery_rpm_enc | YES | Smoothed median RPM for delivery city — same | None |

**Key safeguard:** `compute_target_encodings()` is called on training rows only. Validation and December rows call `build_features()`, which only does lookups into the pre-computed dict — it never re-fits. New cities fall back to the global mean RPM automatically.

### Error analysis results (Sep-Oct, LGBM no-qs, clean rows)

Overall clean MAE: **$88** (9,356 clean rows, 167 outliers excluded).

**By equipment:**

| Equipment | n_clean | MAE_clean |
|-----------|---------|-----------|
| Reefer    | 2,351   | $107      |
| Flatbed   | 1,738   | $103      |
| Dry Van   | 5,267   | $74       |

Reefer and Flatbed are harder: Reefer is temperature-controlled (more demand volatility), Flatbed carries over-dimensional loads where spot pricing is less uniform. Dry Van is the commodity segment with the most data and most predictable pricing.

**By distance band:**

| Band        | n_clean | MAE_clean |
|-------------|---------|-----------|
| <300 mi     | 766     | $34       |
| 300-700 mi  | 2,469   | $54       |
| 700-1500 mi | 3,462   | $81       |
| 1500+ mi    | 2,659   | $143      |

Longer hauls have higher absolute MAE, as expected (rates are larger and lane data is sparser for cross-country moves). The model is well-calibrated on the short and medium bands.

**Seen vs unseen:**

| Subset | n_clean | MAE_clean |
|--------|---------|-----------|
| Seen   | 8,788   | $88       |
| Unseen | 568     | $94       |

The gap is only $6 (7%). This confirms LGBM generalises well to new cities using lat/lon and market features — the main concern for the Nov-Dec submission.

**10 worst lanes (clean MAE):**

All top-10 worst lanes have only 1 clean validation observation, making them statistically irreliable. 8 of 10 are "sparse" (1–4 training loads). 2 are long-haul Flatbed (Bakersfield→Nashville, Oklahoma City→Hartford). No systematic model failure — these are inherently noisy lanes.

**By week:**

| Week | n_clean | MAE_clean |
|------|---------|-----------|
| 36   | 1,076   | $64       |
| 37   | 1,113   | $76       |
| 38   | 1,086   | $99       |
| 39   | 1,033   | $121      |
| 40   | 1,066   | $94       |
| 41   | 1,069   | $83       |
| 42   | 1,085   | $84       |
| 43   | 1,048   | $85       |
| 44   | 780     | $89       |

Error spikes in weeks 38-39 (late September), then stabilises at ~$84-89 for all of October. Late September is the period immediately after the training window closes — the model's lane medians were estimated on a different market condition and take a few weeks to stabilise. This is a normal warm-up effect.

Three charts saved to `reports/figures/`: distance band MAE, weekly MAE trend, actual vs predicted scatter.

### New-city simulation

Removed 8 random training cities per seed, retrained, evaluated on Sep-Oct rows touching removed cities vs the rest.

| Seed | n_new_clean | LGBM (new) | Base (new) | LGBM (rest) | Base (rest) |
|------|-------------|-----------|-----------|------------|------------|
| 42   | 2,144       | $104      | $224      | $85        | $87        |
| 123  | 2,106       | $83       | $154      | $89        | $90        |
| 456  | 2,030       | $95       | $173      | $88        | $88        |
| **Avg** | **2,093** | **$94** | **$184** | **$87** | **$88** |

**Key result:** LGBM on new-city rows ($94 avg) is 49% better than the baseline's equipment fallback ($184 avg). The baseline falls back to equipment-level median only (no distance, no location signal), while LGBM can still use lat/lon, distance, market_index, and city encodings that fall back to global mean. For established lanes (rest), LGBM and baseline are nearly tied ($87 vs $88). This validates the choice of LGBM for the 8 new cities in Nov-Dec.

### Quantile model results (P10/P90)

Trained LightGBM quantile models (alpha=0.10 and 0.90) with the same feature set, same early-stopping split.

| Rows       | Coverage | Avg interval width |
|------------|----------|--------------------|
| All rows   | 45.6%    | $186               |
| Clean rows | 46.3%    | $179               |

Coverage is 46%, well below the 80% target for a calibrated P10-P90 interval. The intervals are too narrow — the model is overconfident about its uncertainty. Likely causes: (1) the RPM target compresses tails before conversion back to dollars, (2) gradient-boosted trees with L2 objective underestimate tails, (3) early-stopping on MAE may bias the quantile calibration. For the submission the point estimate from the main model is used. If interval estimates were needed in production, recalibration with isotonic regression on a held-out set would widen the bands to target coverage.

---

## Step 5 revised (overnight run, 2026-12-08)

### Code restructure
- Rolling folds had been deleted from analysis.py in the last commit, but step 6 needs their best iterations. Brought them back in **train.py** (`run_rolling_folds`), which writes `reports/results/rolling_folds.csv`. predict.py reads that file.
- One fit/predict path, used everywhere: `train.fit_lgbm()` / `train.predict_lgbm()`. The main split, folds, new-city test, quantiles and the final model all call it, so they can't drift apart.
- `baseline.baseline_reference()` returns baseline prediction, seen mask and outlier mask for any train/eval pair. Every model is scored on the same flagged rows.
- `data.main_split()` and `data.fold_split()` are the only places that split by date. `haversine_miles` now lives only in data.py (it was duplicated in features.py and explore.py).
- explore.py read `data/train_test.csv`, which doesn't exist; it now uses the shared loaders.
- Encodings for a fold or the main split are fit on gradient rows only, so the early-stopping month is out-of-sample for the encodings too. The baseline uses all training rows before the window. (Before, train.py and the folds did this inconsistently.)
- market_index imputation changed from per-month median to **same-day median**: the index moves day to day, so other loads on the same date are a better guess. Affects <1% of rows.
- PATH `python` (3.12) has every package; the 3.14 install has ruff but no matplotlib. Ruff settings live in pyproject.toml (line length 100, rules E/F/W/B/I).

### Finding: the model under-predicted Sep-Oct by ~$70/load
Diagnostic on the main split: LightGBM bias -$82 (Sep) and -$71 (Oct) on clean rows, while the baseline was only -$10 to -$14. Early stopping also halted at ~58 trees.

Cause: the link between market_index and the price **level** drifted during 2025. Monthly numbers (clean training rows; "rel" = median of RPM / lane median RPM):

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct |
|---|---|---|---|---|---|---|---|---|---|---|
| mean market_index | 0.93 | 1.00 | 1.07 | 1.21 | 1.30 | 1.28 | 1.20 | 0.98 | 0.89 | 0.96 |
| rel price | 0.96 | 0.97 | 1.00 | 1.00 | 1.01 | 1.03 | 1.01 | 1.00 | 1.00 | 1.00 |

January had a soft index and prices 4% under their lane median. September had an even softer index, but prices sat right at the median. Within any single month, market_index still correlates positively with relative price (0.11 to 0.36). So the model learned "soft index = January prices" and applies that to later soft months. Weekly check: the worst weeks (38-39, market_index 0.87-0.89, the lowest of the hold-out) have the largest under-prediction (-$85, -$111).

This matters for Nov-Dec, where market_index averages 0.92-0.94.

### Decision: recency weighting (half-life 90 days)
Tested on the 4 rolling folds (scratch experiment, clean MAE): current $72 avg; recency-weighted $69; a "market_index minus trailing 28-day mean" feature $71 but very unstable (Aug $89 vs $70, Sep $60 vs $93); both together $76. Recency weighting was the only change that was equal or better on every fold, including Aug. The half-life was picked once (about a quarter) and not tuned.

Why it makes sense: like a broker trusting last month's quotes more than January's. The final model is fit through October, so Aug-Oct (the soft-index months with normal prices) get the most weight, and those are closest to Nov-Dec.

Rejected: the market-deviation feature (unstable across folds), and "LGBM log-rate target" (worse everywhere).

### Results with the restructured code (python -m src.train)

Main split, train Jan-Aug, validate Sep-Oct (9,523 rows, 167 outliers, 577 on unseen lanes):

| Model | MAE all | RMSE all | MAPE all | MAE clean | RMSE clean | MAPE clean | seen (clean) | unseen (clean) | bias (clean) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | $154 | $695 | 6.8% | $89 | $138 | 3.7% | $82 | $184 | -$12 |
| LGBM + quote_signal | $117 | $678 | 5.1% | $53 | $82 | 2.2% | $52 | $69 | -$40 |
| LGBM unweighted | $150 | $674 | 6.7% | $88 | $118 | 4.0% | $87 | $100 | -$74 |
| LGBM log-rate target | $160 | $656 | 6.7% | $101 | $140 | 4.1% | $102 | $97 | -$94 |
| **LGBM final** | **$146** | **$674** | **6.5%** | **$84** | **$114** | **3.8%** | **$83** | **$94** | **-$70** |

Rolling folds, clean MAE:

| Model | Jul | Aug | Sep | Oct | Avg |
|---|---|---|---|---|---|
| Baseline | $107 | $94 | $90 | $83 | $93 |
| LGBM + quote_signal | $43 | **$115** | $48 | $54 | $65 |
| LGBM unweighted | $56 | $70 | $92 | $68 | $72 |
| **LGBM final** | $56 | **$67** | $89 | $61 | $68 |

Rolling folds, MAE all rows: Baseline $165 avg, LGBM final $134, unweighted $138, +qs $131 (Aug: +qs $181, worse than the baseline's $169).

Final model best iterations per fold: Jul 615, Aug 275, Sep 68, Oct 58, **average 254**. That's the tree count for the final model.

How to read the main split: the final model only beats the baseline by $5 clean on Sep-Oct, because Sep has the softest index (see the bias finding). On the folds it wins by $25 on average. The Oct fold ($61) vs the main split's October weeks (~$80) shows how much one extra month of recent data helps, which is why the final model is retrained through October.

Top feature importance (gain, main split): lane_rpm_enc 54%, straight_line_dist 16%, distance 14%, log_distance 4.5%, market_index 3.0%, equipment 2.7%, weight 2.3%.

### 5a. Error analysis (final model, Sep-Oct, clean rows; python -m src.analysis)
- **Equipment**: Dry Van $72 (n=5,267), Flatbed $97 (1,738), Reefer $102 (2,351). WHY: Reefer and Flatbed are pricier per mile and have fewer loads per lane, so their lane averages are noisier. Dry Van is the high-volume commodity segment.
- **Distance**: <300 mi $29, 300-700 $51, 700-1500 $77, 1500+ $141. WHY: dollar error scales with the size of the bill. In % terms the bands are similar. The baseline is slightly better below 700 mi ($27/$44); LightGBM wins on long hauls ($141 vs $165), where lanes are sparse and distance/location features help.
- **Seen vs unseen lane**: $83 (8,788) vs $94 (568). WHY: unseen lanes lose the lane encoding, but distance, coordinates and city encodings still carry most of the signal. The baseline's gap is $82 vs $184.
- **10 worst lanes** (at least 5 clean Sep-Oct loads, so one bad load can't top the list): all long-haul (1,339-2,990 mi), mostly Dry Van into or out of Phoenix/Bakersfield/LA, with only 6-17 training loads. Worst: Montgomery->Phoenix $231 (7 val loads, 8 train loads). WHY: long distance multiplies any per-mile error, and few training loads make the lane encoding noisy. Full table in reports/results/errors_by_worst_lanes.csv. (I changed the rule from the earlier version: with no minimum, the list was all single-load lanes, which is noise, not a pattern.)
- **By week**: $60 (wk 36), $73, $96, **$116 (wk 39)**, $89, then flat $79-84 for weeks 41-44. WHY: weeks 38-39 had the softest market_index of the period (0.87-0.89), where the model's level drift bites hardest (bias -$85 / -$111).
- Charts: reports/figures/rolling_folds.png, mae_by_distance_band.png, mae_by_week.png. The old actual_vs_predicted.png was removed: it added little beyond the tables.

### 5b. New-city test (8 cities hidden from Jan-Aug training, 3 seeds, clean MAE on Sep-Oct)

| Seed | new-city loads | LGBM new | Baseline new | LGBM rest | Baseline rest |
|---|---|---|---|---|---|
| 42 | 2,479 | $87 | $183 | $85 | $89 |
| 123 | 2,399 | $92 | $181 | $85 | $90 |
| 456 | 2,400 | $85 | $171 | $82 | $89 |
| **mean** | 2,426 | **$88** | **$178** | **$84** | **$89** |

The model loses only ~$4 on new-city loads; the baseline's equipment fallback doubles its error. So the ~12% of Nov-Dec loads touching a new city should cost about $88 clean MAE vs ~$84 elsewhere. The seed now uses numpy's default_rng; city counts differ from the earlier run.

### 5c. P10-P90 price ranges (quantile LightGBM, alpha 0.1 / 0.9, same features and weights)
Sep-Oct coverage 55.5% (all rows) / 56.5% (clean), target ~80%. Average width $214 / $210. Misses are lopsided: 43% of actuals sit above P90 and only 1.3% below P10. So the range isn't just too narrow, it's shifted down by the same level drift as the point model. Not used in the submission. Fix for production: recalibrate on the most recent month (e.g. shift/widen so that last month's coverage hits 80%) before quoting ranges.

### 5d. Leakage audit (final model)

| Feature | Known at quote time? | How it is computed without validation data |
|---|---|---|
| distance, log_distance | Yes, on the tender | Direct from the row |
| weight | Yes, declared by shipper | abs() of the row value; missing -> median of the same file |
| pickup/delivery lat, lon | Yes, city is known | From the row; December rows look them up from training data by city |
| straight_line_dist, dist_ratio, dist_anomaly | Yes | Haversine from the row's coordinates |
| equipment_code | Yes | Fixed category order |
| day_of_week | Yes, pickup date | From the row's date |
| market_index | Yes, a daily market number on every row | From the row; missing -> same-day median. December uses each date's mean from validation.csv (an input, not a price) |
| lane_rpm_enc, pickup_rpm_enc, delivery_rpm_enc | Yes, history only | `compute_target_encodings()` on the training rows of each split only (Jan-Jul for the main split, Jan-Oct for the final model). Validation rows only do lookups; unknown lane -> equipment mean, unknown city -> global mean |
| (sample weights) | n/a | From training dates only |
| quote_signal | Known, but **excluded** | Non-stationary: its link to price flips by month and is ~0 in Aug/Nov/Dec |

No feature uses a price from the evaluation period. Outlier rows are flagged in evaluation using training medians only.

### Other decisions
- reportlab install failed twice (PyPI read timeout, slow connection). The report PDFs will be built with matplotlib's PdfPages instead (no extra dependency).

---

## Step 5 fix found during step 6: outlier rule failed on tiny lanes

The first final run predicted up to $16,102 for one load ($8-10/mile on some lanes). Cause: lanes with only 1-2 training loads. With two loads, the "lane median" is their average, so a $6.55/mile error next to a $2.25 load is only 1.5x the median and survives the 2x rule. 33 lane groups had a median above $4/mile, all with 1-2 loads. The trees then memorised those prices for those exact coordinates.

**Fix (`data.reference_rpm`)**: keep the same [0.5x, 2x] rule but change the reference price. Lanes with >= 3 loads (MIN_LANE_LOADS) use the lane median as before. Smaller lanes use the median of the same equipment and distance band (short hauls cost more per mile, so the band matters). The same function flags evaluation rows (with training rows as the reference), so training cleaning and evaluation flagging can't disagree. Effect: 677 training rows dropped from Jan-Oct (was 629); 533 from Jan-Aug (was 486). Sep-Oct flagged rows: 144 (1.5%), was 167. Max prediction now $7,037, in line with the longest Reefer hauls.

All step 5 numbers were re-run after this fix. **These supersede the "Step 5 revised" tables above:**

Main split (train Jan-Aug, validate Sep-Oct; 9,523 rows, 144 outliers, 588 on unseen lanes):

| Model | MAE all | RMSE all | MAPE all | MAE clean | RMSE clean | MAPE clean | seen (clean) | unseen (clean) | bias (clean) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | $144 | $643 | 6.2% | $88 | $134 | 3.7% | $82 | $183 | -$12 |
| LGBM + quote_signal | $110 | $635 | 4.7% | $54 | $82 | 2.2% | $53 | $63 | -$44 |
| LGBM unweighted | $149 | $644 | 6.6% | $93 | $123 | 4.2% | $93 | $93 | -$85 |
| LGBM log-rate target | $157 | $649 | 6.5% | $102 | $139 | 4.1% | $102 | $99 | -$99 |
| **LGBM final** | **$142** | **$642** | **6.3%** | **$86** | **$116** | **3.9%** | **$86** | **$91** | **-$75** |

Rolling folds, clean MAE: Baseline 105/92/89/83 (avg $92); LGBM+qs 35/**114**/48/55 ($63); unweighted 51/63/99/68 ($70); **final 50/63/92/61 ($67)**.
Rolling folds, all-rows MAE: Baseline avg $146; +qs $117 (Aug $163 vs baseline $141); unweighted $124; **final $120** (Aug $113).
Final model best iterations: 1093, 652, 68, 58 -> **468 trees** for the final model.
Feature importance (gain): lane_rpm_enc 41%, straight_line_dist 23%, distance 18%, log_distance 5.4%, market_index 4.3%, weight 3.2%, equipment 3.0%, day_of_week ~0%.

quote_signal regime (corr with lane median RPM, cleaner reference now): Jan +0.95, Feb +0.96, Mar +0.96, Apr -0.96, May -0.96, Jun +0.96, Jul -0.96, **Aug -0.03**, Sep +0.97, Oct -0.96, **Nov +0.00, Dec -0.02**. Even starker than before.

Error analysis (clean, Sep-Oct): Dry Van $74 / Flatbed $101 / Reefer $103. Distance <300 $29, 300-700 $51, 700-1500 $80, 1500+ $144. Seen $86 (8,801) vs unseen $92 (578). Weeks: 36 $61, 37 $75, 38 $99, 39 $121, 40 $91, 41-44 $79-86. Worst lanes still all long-haul Dry Van with 4-17 training loads (Montgomery->Phoenix $241).

New-city test (mean of 3 seeds, ~2,425 new-city loads): LGBM $89 vs baseline $178 on new-city loads; $86 vs $89 on the rest.

P10-P90: coverage 54.7% all / 55.6% clean; 44% above P90, 1% below P10; average width $203.

---

## Step 6: final predictions (src/predict.py)

### 6a. Final model
- Fit on all Jan-Oct rows after outlier removal (47,323 rows), recency-weighted, no quote_signal, rate-per-mile target.
- **468 trees** = mean best iteration over the 4 rolling folds (read from reports/results/rolling_folds.csv). No early stopping on anything after October.
- Encodings fit on all Jan-Oct rows.
- Note for review: the fold best iterations vary a lot (1093 to 58). The Sep and Oct folds stop very early because the early-stopping month itself has shifted prices. The mean is what the plan called for; I didn't tune this.

### 6b. validation_predictions.csv
Template read, predicted_rate mapped by load_id (row and column order kept), rounded to cents. 12,000 rows, all positive and finite (min $170.59, max $7,036.56).

### 6c. december-chart-inputs.csv
- The real file is `december-chart-inputs.csv` in the project root (the plan said data/december_chart_inputs.csv; that path doesn't exist here). Filled in place. Re-read as text so the six input columns are written back byte-for-byte; verified with a diff against the original.
- lat/lon: looked up by city name from training (each city has exactly one coordinate pair).
- market_index: each December date's mean over validation.csv loads.
- Weight, dist_anomaly, day of week etc. come from the same clean() + build_features() path as training.

### 6d. score.py
`python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv` passes: "Validated 12,000 final predictions. Validated 31 fixed December predictions." Chart at scorer_results/candidate_december.png. score.py and the template are unchanged.

### 6e. December sanity check
- Lexington->Fort Wayne Dry Van history (21 loads, 351-379 mi): $758-934 over Jan-Oct; monthly means Jan $781, May $916 (peak market), Sep $778, Oct $834.
- December predictions: $817-842, mean $831. Weekday means: Thu $842, Fri $839, Wed $837, Tue $830, Mon $826, Sat $825, Sun $818. corr(daily market_index, prediction) = 0.94.
- **Plain-language explanation**: The December quote for this 360-mile Dry Van load moves in a weekly cycle between about $817 and $842. The movement comes from the market index: in the Nov-Dec data the index peaks every Thursday and dips every Sunday, so quotes are highest mid-to-late week and lowest on weekends. Day of week on its own adds almost nothing to the model; the weekly shape belongs to the market. The level, about $831, sits inside the lane's recent history ($778-865 in Sep-Oct). The market is much softer than in spring (index ~0.93 vs 1.30 in May), but from August to October prices held near normal despite a soft index, and the recency-weighted model follows that recent behaviour rather than January's.
- Nothing looked wrong: no spikes, not flat, plausible level. One thing a reviewer may ask about: Christmas Day (a Thursday) gets one of the highest quotes, purely because its market_index is high (1.045). The model has no holiday knowledge.
- Chart: reports/figures/december_vs_history.png.

### 6f. Validation sanity check
- $/mile quantiles: predicted P1/P25/P50/P75/P99 = 1.75/2.00/2.14/2.32/2.95 vs training 1.72/1.99/2.15/2.34/2.99. Rate quantiles match within ~1% except P99 (+0.6%).
- Median $/mile by equipment identical to training (Dry Van 2.04 vs 2.05, Flatbed 2.21 vs 2.22, Reefer 2.31 vs 2.31).
- New-city loads (1,447): median predicted $2.17/mile vs $2.14 for the rest, so they look normal, not defaulting to a flat value.
- Highest $/mile predictions are short Texas Reefer hauls (~$3.3/mile, 70-116 mi), consistent with short hauls costing more per mile. No negatives.
- Chart: reports/figures/predictions_vs_training.png.

---

## Step 6b: last-month level correction (adopted after step 6 first pass)

### Finding
Adding a bias column to the error tables showed most of the main-split error was level: clean MAE $86 with bias -$75, negative in every equipment type, distance band and week. On the rolling folds the (then) final model under-predicted in **every** fold: Jul -$28, Aug -$49, Sep -$82, Oct -$40 (the baseline's bias was mixed in sign). Cause: prices drifted upward through 2025 (median $/mile 2.03 in Jan to 2.16 in Oct, `reports/results/price_level_by_month.csv`), and no tree feature can extrapolate a trend. A model scored on the month after its training data always lags.

### Decision
`train.with_level_fix()`: multiply predictions by the median actual/predicted ratio on the most recent month the model did not train on. Folds and main split measure it on the early-stopping month (the model's gradient rows end before it). The final model measures it on **October** with a model trained on Jan-Sep (same 468 trees). Real-life version: a pricing desk checks last month's quotes against what loads actually paid and nudges the whole rate card.

Why it's safe: it's a single number per model (1.006 to 1.028 on the folds, **1.0213** for the final model), it's measured on data before the evaluation window, and it was checked on all 4 folds before adoption (scratch test, then reproduced in train.py as "LGBM no level fix" vs "LGBM final").

Caveat: the early-stopping month is also used to stop training, so the factor is measured on rows that influenced the tree count (not the trees themselves). It's a single scalar, so the optimism is small. In the final model the October check uses a model that never saw October at all.

### Results (python -m src.train; these supersede all earlier tables)

Main split (train Jan-Aug, validate Sep-Oct; 9,523 rows, 144 outliers, 588 unseen-lane rows):

| Model | MAE all | RMSE all | MAPE all | MAE clean | RMSE clean | MAPE clean | seen | unseen | bias |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | $144 | $643 | 6.2% | $88 | $134 | 3.7% | $82 | $183 | -$12 |
| LGBM + quote_signal | $95 | $631 | 4.1% | $39 | $69 | 1.6% | $37 | $62 | -$15 |
| LGBM unweighted | $123 | $637 | 5.5% | $67 | $96 | 3.0% | $66 | $92 | -$46 |
| LGBM log-rate target | $129 | $641 | 5.4% | $73 | $107 | 3.0% | $73 | $77 | -$64 |
| LGBM no level fix | $142 | $642 | 6.3% | $86 | $116 | 3.9% | $86 | $91 | -$75 |
| **LGBM final** | **$124** | **$637** | **5.5%** | **$68** | **$97** | **3.0%** | **$67** | **$92** | **-$47** |

(seen/unseen/bias are clean-row values.)

Rolling folds, clean MAE (Jul/Aug/Sep/Oct, avg): Baseline 105/92/89/83 ($92); LGBM+qs 34/**115**/30/50 ($57); unweighted 53/54/73/61 ($60); no level fix 50/63/92/61 ($67); **final 52/56/74/50 ($58)**.
Rolling folds, all-rows MAE avg: Baseline $146; +qs $111 (Aug $163, worse than baseline $141); unweighted $114; no level fix $120; **final $112** (Aug $106).
Level factors per fold: 1.028, 1.006, 1.012, 1.021. Best iterations unchanged: 1093/652/68/58 -> 468 trees.

Notes for honesty:
- On Aug alone, unweighted+level fix ($54) edges the final model ($56). Weighting still wins on average ($58 vs $60) and clearly on Oct ($50 vs $61), so I kept it.
- LGBM+quote_signal now averages $57, about level with the final model, but it is the worst model of all in Aug ($115, vs baseline $92). Nov-Dec look like Aug for quote_signal (correlation ~0), so it stays out.

### Re-run analysis (python -m src.analysis), final model with level fix, Sep-Oct clean rows
- Equipment: Dry Van $56, Flatbed $84, Reefer $84.
- Distance: <300 $23, 300-700 $39, 700-1500 $62, 1500+ $116.
- Seen $67 (8,801) vs unseen $92 (578). Unseen bias is +$7 while seen is -$50: the level fix helps seen lanes most.
- Weeks: 36 $50, 37 $59, 38 $79, 39 $96 (market_index 0.871, bias -$89), 40 $75, 41-44 $62-67.
- Worst lanes: long-haul Dry Van, 4-17 training loads; Montgomery->Phoenix $194.
- New-city test (mean of 3 seeds): LGBM $95 vs baseline $178 on new-city loads; $68 vs $89 on the rest.
- P10-P90: raw coverage 54.7% (44% above P90); after shifting both bounds by the level factor, 66.9% (31% above P90, 1.8% below P10), width ~$206. Still short of 80%: the ranges are also too narrow, not just shifted.

### Final predictions (python -m src.predict)
- Level correction measured on October: **1.0213**.
- Validation: min $174.22, max $7,186.32. $/mile P1/P25/P50/P75/P99 = 1.79/2.04/2.19/2.37/3.01 (training 1.72/1.99/2.15/2.34/2.99): about 2% above the Jan-Oct average, which is the intended level correction toward recent prices. Median $/mile by equipment: Dry Van 2.09, Flatbed 2.26, Reefer 2.36 (training 2.05/2.22/2.31). New-city loads: median $2.22/mile vs $2.18 for the rest.
- December: **$835-860, mean $849**. Weekday means: Thu $860, Fri $857, Wed $855, Tue $848, Mon $843, Sat $843, Sun $835. corr(market_index, prediction) = 0.94. The lane's October mean was $834 (3 loads: $841, $796, $865), so December sits ~2% above October, in line with the level correction, and well inside the year's $758-934 range.
- **Updated plain-language explanation (6e)**: The December quote for this 360-mile Dry Van load moves in a weekly cycle between about $835 and $860. The movement comes from the market index: in the Nov-Dec data the index peaks every Thursday and dips every Sunday, so quotes are highest mid-to-late week and lowest on weekends. Day of week on its own adds almost nothing to the model; the weekly shape belongs to the market. The level, about $849, is close to the lane's October average ($834) and inside its range for the year. The market is much softer than in spring (index ~0.93 vs 1.30 in May), but from August to October prices held near normal despite a soft index, and the model follows that recent behaviour, plus a 2% correction for the upward price drift it measured on October.
- score.py passes.

---

## Step 7: deliverables

### 7a. README.md
Replaced the starter readme.md (renamed to README.md), keeping its task description in a "Task" section with the real hyphenated file paths. Includes results tables, repo structure, cmd and bash run instructions, and a table mapping every report number to the script and CSV that produces it.

### 7b. requirements.txt
Pinned to installed versions of what is actually imported: lightgbm 4.7.0, matplotlib 3.11.2, numpy 2.4.4, pandas 3.1.2. Removed scikit-learn (never imported).

### 7c. Report
- reports/report.md is the source; reports/report.pdf (6 pages) is rendered from it by `python -m src.report_pdf`.
- reportlab couldn't be installed (PyPI timed out twice), so src/report_pdf.py renders a small Markdown subset (headings, paragraphs with bold, bullets, tables, images, page breaks) with matplotlib's PDF backend. Text widths are measured at 720 dpi so word spacing is exact in the PDF.
- Numbers in the report come from the scripts' printed output and reports/results/*.csv. Two analyses that started in scratch scripts (monthly price level, weekly bias) were moved into analysis.py first, so the report only quotes reproducible numbers. The market-deviation feature experiment appears only here in NOTES, not in the report, because it isn't in the repo.

### 7d. Loom prep
reports/loom_prep.md -> reports/loom_prep.pdf (4 pages): timed 2:45 script (~430 words), cheat card, 15 interview Q&As, glossary. **Gitignored** (reports/loom_prep.*): it's personal interview prep and the repo is public.

### 7e. Refactor pass and clean run
- predict.py: the outlier drop on the full data happened twice (once in main, once in fit_final_model); now done once and passed in.
- analysis.py: docstring corrected (the regime and price-level tables use all Jan-Oct rows, not the main split).
- README: removed a stale mention of plot sampling.
- ruff (E, F, W, B, I; line length 100): all checks pass, all files formatted.
- Clean-state run: deleted reports/results, reports/figures, scorer_results, caches, validation_predictions.csv and the PDFs; restored december-chart-inputs.csv to its original empty predictions; ran every script in README order (3 min 9 s). All regenerated CSVs, figures and both prediction files are **byte-identical** to the committed versions, so results are reproducible. score.py passes.

### 7f. Public-repo check
- Searched all tracked and to-be-tracked text files, and the full git history, for personal Windows paths, AppData, the user's name and email, and key/token patterns. Nothing found (only a variable called `token` in report_pdf.py).
- .gitignore excludes CLAUDE.md, the assessment PDF (*.pdf except reports/report.pdf), caches, .claude/, MORNING_SUMMARY.md, reports/loom_prep.* and scorer_results/.

---

## Morning review fixes (2026-12-08)

### Fix 1: official file names
Moved the provided CSVs (git mv, contents unchanged) to `data/train_test.csv`, `data/validation.csv`, `data/validation_predictions_template.csv`, `data/december_chart_inputs.csv`, so the official command works as written:
`python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv`. Paths live only in src/config.py (`DATA_DIR`). README updated. Predictions were byte-identical after the move.

### Fix 2: level-correction leak check
Printed the actual date ranges each fold used (old code, with early stopping):

| Fold | Trees fit on | Factor measured on (= early-stop month) | Evaluated on |
|---|---|---|---|
| Jul | Jan 1 - May 31 | Jun | Jul |
| Aug | Jan 1 - Jun 30 | Jul | Aug |
| Sep | Jan 1 - Jul 31 | Aug | Sep |
| Oct | Jan 1 - Aug 31 | Sep | Oct |
| Main split | Jan 1 - Jul 31 | Aug | Sep-Oct |
| Final model | checker trained Jan-Sep | Oct | Nov-Dec |

**Verdict: no leak.** No fold measured the factor on its own evaluation month, and the trees that measured it never trained on the month it was measured on. The one weak spot: that month was also the early-stopping month, so it influenced the tree count (not the trees). Fix 3 removes early stopping, which closes this completely.

### Fix 3: fixed tree count chosen on the folds
- Early stopping removed everywhere. Each fold now trains on **all** months before the evaluated month (before, the month before was held out for early stopping), with a fixed tree count. The level factor comes from a separate "checker" model trained on everything before the last training month, predicting that month (`train.fit_with_level_fix`). This is exactly the procedure the final model uses (checker Jan-Sep -> October factor; final model Jan-Oct).
- Months the factor is measured on (new code): Jul fold -> Jun, Aug -> Jul, Sep -> Aug, Oct -> Sep, main split -> Aug, final -> Oct. Always before the evaluated month; never seen by the checker.
- Tree search (`train.choose_tree_count`, `reports/results/tree_count.csv`), clean MAE of the final model on the folds:

| Trees | Jul | Aug | Sep | Oct | Avg |
|---|---|---|---|---|---|
| **200** | 71.9 | 51.4 | 63.8 | 60.9 | **62.0** |
| 400 | 70.3 | 51.5 | 66.0 | 62.1 | 62.5 |
| 600 | 69.7 | 51.5 | 67.3 | 63.4 | 63.0 |
| 800 | 69.6 | 51.5 | 68.0 | 64.4 | 63.4 |
| 1000 | 69.0 | 51.2 | 68.7 | 65.0 | 63.5 |

Chosen: **200 trees** (best average; ties on whole dollars would go to the smaller count). Each model is fit once with 1,000 trees and smaller counts use its first trees (`num_iteration`), which is identical to training that many trees. Caveats: 200 is the edge of the grid, and it was chosen on the same folds I report, so the fold numbers are slightly optimistic.

### Before / after (these supersede all earlier tables)

Main split (train Jan-Aug, validate Sep-Oct):

| Model | MAE all | RMSE all | MAPE all | MAE clean | RMSE clean | MAPE clean | seen | unseen | bias |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | $144 | $643 | 6.2% | $88 | $134 | 3.7% | $82 | $183 | -$12 |
| LGBM + quote_signal | $109 | $634 | 4.6% | $54 | $81 | 2.2% | $52 | $74 | -$38 |
| LGBM unweighted | $117 | $636 | 5.1% | $62 | $91 | 2.6% | $60 | $85 | -$45 |
| LGBM log-rate target | $108 | $633 | 4.8% | $52 | $79 | 2.3% | $52 | $63 | -$32 |
| LGBM no level fix | $139 | $642 | 6.0% | $84 | $115 | 3.6% | $84 | $84 | -$77 |
| **LGBM final** | **$110** | **$634** | **4.8%** | **$54** | **$82** | **2.3%** | **$52** | **$87** | **-$29** |

Before (early stopping, 468 trees): final $124 all / $68 clean.

Rolling folds, clean MAE (Jul/Aug/Sep/Oct, avg):
- Baseline 105/92/89/83 ($92)
- LGBM + quote_signal 39/**102**/62/54 ($64)
- LGBM unweighted 69/52/72/57 ($62)
- LGBM no level fix 46/58/96/56 ($64)
- **LGBM final 72/51/64/61 ($62)**. Before: 52/56/74/50 ($58).

All rows, avg: baseline $146, final $116 (before $112), no level fix $118, unweighted $116, +qs $118.
Level factors per fold: 1.029, 1.006, 1.021, 1.039. Clean bias: no level fix -4/-40/-91/-38 (still under-predicts every fold); final +66/-27/-43/+53.

**What changed in the conclusions (be honest about this):**
- The old fold numbers flattered the level correction. Old fold models were one month staler (the month before evaluation was held out for early stopping), which inflated the drift the correction fixes. Under the corrected protocol the correction helps Aug ($51 vs $58) and Sep ($64 vs $96) but hurts Jul ($72 vs $46) and Oct ($61 vs $56), where it overshoots. Average $62 vs $64 clean, $116 vs $118 all rows. **I kept it**: it wins on average and in August (the Nov-Dec proxy), but it is a modest win, and the report now says so.
- Recency weighting now ties on the folds ($62 vs $62) and wins on the main split ($54 vs $62). Kept (no change to the locked model; flagged in MORNING_SUMMARY for review).
- The log-rate target is level with the final model on the main split ($52 vs $54). Not run on the folds; kept RPM per the locked plan.
- quote_signal is still the worst model in August ($102 vs baseline $92). Decision unchanged.

Analysis (final model, Sep-Oct clean): Dry Van $43, Reefer $66, Flatbed $70.5; distance <300 $15, 300-700 $28, 700-1500 $48, 1500+ $96 (baseline $163); seen $52 vs unseen $87; worst lane Montgomery->Phoenix $165; weeks 38-39 $67/$91 (bias -$86.5 in week 39), Oct weeks $42-47.
New-city test (mean of 3 seeds): LGBM $88.0 vs baseline $177.6 on new-city loads; $53.9 vs $88.8 on the rest.
P10-P90 (main split): raw coverage 44.8% (53% above P90), level-shifted 69.4%, width $143.
Feature importance: lane_rpm_enc 37%, straight_line_dist 26%, distance 18%, log_distance 6%, market_index 4%.

Final predictions: 200 trees, October level factor **1.0196**. Validation min $174.14, max $7,248.34; median $/mile Dry Van 2.08 / Flatbed 2.26 / Reefer 2.36. December **$835-855, mean $846** (Thu $855, Sun $835), corr with market_index 0.95. score.py passes with the official command.

### Fix 4 (optional extra): calibrated P10-P90 ranges
`analysis.calibrated_ranges()`, output `reports/results/calibrated_ranges.csv`. Not part of the submitted file.
- For a month, point, P10 and P90 come from models trained on all months before it. The bounds get the point model's level correction.
- Calibrated range = point - s * (point - P10) to point + s * (P90 - point). s is the 80th percentile, over October loads, of the stretch each load would need to fall inside (models trained Jan-Sep). Distances are floored at $1.
- **s = 1.47.** Coverage (all rows):

| Month | Raw coverage | Raw avg width | Calibrated coverage | Calibrated avg width |
|---|---|---|---|---|
| Oct (tuned on) | 62.7% | $148 | 79.9% | $216 |
| Aug (not tuned on) | 67.6% | $134 | 81.2% | $197 |
| Sep (not tuned on) | 67.2% | $154 | 81.8% | $226 |

The check months come before the tuning month in time (Nov-Dec has no labels, and Oct is the latest labelled month). Each check month is still predicted only by models trained on earlier months, and the factor never saw it. It's a fair out-of-sample check, though not a forward-in-time one.
