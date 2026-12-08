# Freight Rate Prediction: Report

Spotter ML Engineer take-home. Code, run instructions and a full decision log (NOTES.md) are in the repository. Every number below is printed by one of the scripts in `src/` and saved under `reports/results/`.

## 1. Problem and data

The task is to predict `posted_rate`, the total price in dollars of a truckload, for 12,000 loads in November and December 2025, and to draw a December price curve for one fixed load (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb).

- **Training data**: 48,000 loads from 1 Jan to 31 Oct 2025, about 4,800 a month. **Prediction data**: 12,000 loads from 1 Nov to 31 Dec 2025. The prediction period comes strictly after the training period, so this is a forecasting problem.
- **Columns**: pickup and delivery city with coordinates, distance, equipment (Dry Van, Reefer, Flatbed), weight, date, `market_index`, `quote_signal`, and the target.
- **Distance drives price**: the correlation between distance and rate is 0.91, so I model **rate per mile** (RPM) and multiply by distance. Median RPM is $2.05 for Dry Van, $2.22 for Flatbed and $2.31 for Reefer.
- **The market moves**: mean `market_index` rose from 0.93 in January to a peak of 1.30 in May, then fell to 0.89 in September. Nov-Dec sits at the soft end (0.92 and 0.94).
- **New cities**: 8 cities appear only in Nov-Dec (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego). 1,447 prediction rows (12.1%) touch one of them, so a pure lane-history lookup cannot price them.

## 2. Data-quality issues and fixes

| Issue | Size | Fix | Why |
|---|---|---|---|
| Negative weights | 292 train, 145 predict | abs() | RPM is normal: a sign error |
| Missing weight | 300 train, 165 predict | File median | Under 1% of rows |
| Missing market_index | 374 train, 249 predict | Same-day median | The index moves daily |
| Weight capped at 47,500 lb | 1,204 rows | Left as is | Trees handle caps |
| Road > 1.6x straight-line distance | 111 rows | Flagged, kept | Mostly real winding lanes |
| Price outliers (e.g. $14/mile) | 677 rows (1.4%) | Dropped from training only | Would teach wrong prices |

**Outliers are dropped from training but kept in every evaluation.** A row is an outlier if its rate per mile is above 2x or below 0.5x the typical rate per mile for that load. Removing them from the test set would make my error look better than it will be in production, so I report error on all rows as the headline and on "clean" rows (outliers excluded) as a second view.

**The first version of the outlier rule had a hole.** I compared each load with its lane median. On a lane with only one or two loads, that median *is* the bad load (or the average of a good and a bad one), so obvious errors survived. My first final run predicted up to $16,102 for one load. I fixed the rule: lanes with fewer than 3 loads are compared with loads of the same equipment and distance band instead. The maximum prediction dropped to $7,186, in line with the longest Reefer hauls. Training cleaning and evaluation flagging use the same function, so they cannot disagree.

## 3. Validation and split approach

**Why a time-based split.** The model will be used on loads that happen after everything it has seen. A random split would mix future loads into training: the model would learn September's prices and be "tested" on other September loads. That flatters the score in two ways. First, the lane price encodings would already contain the test period's prices. Second, the market regime would never change between train and test, which is the hardest part of the real problem. I want the validation to fail in the same way production will fail.

**Main split.** Train on January-August, validate on September-October (9,523 loads). This copies the real setup: 8-10 months of history, then predict the next two months. Inside January-August, the trees are fit on January-July and **August is only used for early stopping**, so September-October never influences any modelling choice. Target encodings (lane and city average prices) are computed from January-July only.

**Rolling monthly folds.** One split is one sample. I also score four folds where each month from July to October is predicted from all months before it (with the month before it used for early stopping). This shows whether a result is stable or a one-month accident.

**August as a regime check.** `quote_signal` turned out to behave differently month by month (Section 4). In August it is unrelated to price, which is exactly how it behaves in November and December. So the August fold is my best stand-in for the real submission, and I treat "does it work in August?" as a gate, not just an average.

**Metric.** The scoring metric is not disclosed, so I report MAE (dollars off per load, my headline because it is easy to explain and robust), RMSE (punishes big misses) and MAPE (percent off). All are reported on all rows and on clean rows, and split into lanes seen vs unseen in training.

![0.92](reports/figures/rolling_folds.png)

| Model | Jul | Aug | Sep | Oct | Average |
|---|---|---|---|---|---|
| Baseline: lane median $/mile x distance | $105 | $92 | $89 | $83 | $92 |
| LightGBM final | $52 | $56 | $74 | $50 | $58 |
| LightGBM + quote_signal | $34 | $115 | $30 | $50 | $57 |
| LightGBM without level correction | $50 | $63 | $92 | $61 | $67 |

*Rolling folds, clean-row MAE. On all rows the final model averages $112 vs $146 for the baseline.*

**Two problems the folds exposed, and the fixes.**

- **Price level drift.** In January the market index averaged 0.93 and prices sat 4% below their lane's typical level. In September the index was even lower (0.89), yet prices were right at their lane's typical level. Prices drifted upward over the year (median $/mile $2.03 in January, $2.16 in October). A tree cannot extrapolate a trend, so every fold under-predicted, by $28 to $82 per load. Two simple fixes: (1) **recency weights**: a load's training weight halves every 90 days back, so recent months count most (picked once, not tuned); (2) a **last-month level correction**: multiply predictions by the median actual/predicted ratio on the most recent month the model did not train on. This is what a pricing desk does when it checks last month's quotes against what loads actually paid. The factor ranged from 1.006 to 1.028 across folds; for the final model it is 1.021, measured on October with a model trained on January-September. The correction improved 3 of 4 folds and the average from $67 to $58.
- **No early stopping on the future.** The final model is retrained on all January-October data with a fixed 468 trees, the average best iteration across the four folds. Nothing from November-December is used to choose anything.

## 4. The quote_signal finding

At first `quote_signal` looked like the best feature I had. With it, September-October clean MAE was about 40% lower. But its overall correlation with price was close to zero, which did not fit. So I measured the correlation month by month, between `quote_signal` and each lane's typical price (this works for Nov-Dec too, where prices are unknown):

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Correlation | +0.95 | +0.96 | +0.96 | -0.96 | -0.96 | +0.96 | -0.96 | -0.03 | +0.97 | -0.96 | +0.00 | -0.02 |
| Behaviour | copies | copies | copies | inverted | inverted | copies | inverted | unrelated | copies | inverted | unrelated | unrelated |

In some months the signal is a near-copy of the price, in others it is a mirror image, and in August, November and December it is noise. The positive and negative months cancel out, which is why the overall correlation looked like zero. The model learned month-specific rules that do not carry over.

This is not classic target leakage: the value is available at quote time. It is a **non-stationary feature**: its relationship to price changes from month to month. The rolling folds show the damage. With `quote_signal`, the model is excellent in "copy" and "inverted" months (Sep $30) but the **worst model of all in August, at $115 vs $92 for the plain baseline**. Since November and December behave like August, I dropped it. Its September-October win was real on paper and would have vanished in production.

## 5. Model choice and results

**Model.** LightGBM predicting rate per mile, times distance. Features: distance (and its log), straight-line distance and road/straight ratio, coordinates, equipment, weight, day of week, `market_index`, and smoothed average rate per mile for the lane, the pickup city and the delivery city (computed from training rows only; an unseen lane falls back to the equipment average and an unseen city to the overall average). There are deliberately **no month or day-of-year features**: November and December never appear in training, so a tree has nothing to learn for those values, and `market_index` carries the time signal instead.

Why LightGBM: the relationships are non-linear (short hauls cost more per mile, equipment premiums differ by region), the data is tabular and mid-sized, and gradient boosting handles mixed features and missing values with little tuning. I kept one fixed, ordinary parameter set and did no hyperparameter search.

| Model | MAE all | RMSE all | MAPE all | MAE clean | RMSE clean | MAPE clean | Seen | Unseen |
|---|---|---|---|---|---|---|---|---|
| Baseline | $144 | $643 | 6.2% | $88 | $134 | 3.7% | $82 | $183 |
| LightGBM, no level correction | $142 | $642 | 6.3% | $86 | $116 | 3.9% | $86 | $91 |
| LightGBM, unweighted | $123 | $637 | 5.5% | $67 | $96 | 3.0% | $66 | $92 |
| LightGBM, log-rate target | $129 | $641 | 5.4% | $73 | $107 | 3.0% | $73 | $77 |
| **LightGBM final** | **$124** | **$637** | **5.5%** | **$68** | **$97** | **3.0%** | **$67** | **$92** |

*Main split: train January-August, validate September-October. Baseline = lane median $/mile x distance. Seen/unseen = clean-row MAE on lanes seen or not seen in training. 144 of 9,523 rows (1.5%) are outliers; 588 rows are on lanes not seen in training.*

The final model cuts clean MAE by 23% and all-rows MAE by 14% against the baseline on the main split, and by 37% (clean) and 23% (all rows) on the rolling-fold average. RMSE on all rows barely moves for any model ($637 vs $643): it is dominated by the 1.5% of outlier rows, which no model can predict. The unweighted variant is level with the final model on this split; I kept recency weighting because it wins on the fold average ($58 vs $60) and clearly in October ($50 vs $61). The most important features are the lane's average price (41% of gain), straight-line distance (23%) and distance (18%), then `market_index` (4%).

## 6. Error analysis, new cities and price ranges

All on the September-October hold-out, final model, clean rows.

- **By equipment**: Dry Van $56, Flatbed $84, Reefer $84. Reefer and Flatbed cost more per mile and have fewer loads per lane, so their averages are noisier.
- **By distance**: under 300 mi $23, 300-700 $39, 700-1,500 $62, over 1,500 $116. Dollar error grows with the size of the bill. LightGBM beats the baseline in every band, most on long hauls ($116 vs $163), where lanes are sparse.
- **Seen vs unseen lanes**: $67 vs $92. Without lane history the model leans on distance, coordinates and city averages, and still does about twice as well as the baseline's fallback ($183).
- **Worst lanes** (at least 5 loads, so one bad load cannot top the list): all long-haul, mostly Dry Van to or from Phoenix and Bakersfield, with only 4-17 training loads. The worst is Montgomery to Phoenix at $194. Long distance multiplies any per-mile error, and few loads make the lane average unreliable.
- **By week**: error peaks in weeks 38-39 ($79, $96), the two weeks with the softest market index (0.89, 0.87). This is where the level drift bites hardest (bias -$89 in week 39). October settles at $62-67.

**New-city test.** To estimate error on the 12% of Nov-Dec loads that touch a new city, I hid 8 random cities from training (every load touching them removed), retrained, and scored September-October loads touching those cities. I repeated this with 3 seeds:

| Seed | New-city loads | LightGBM, new-city loads | Baseline, new-city loads | LightGBM, other loads | Baseline, other loads |
|---|---|---|---|---|---|
| 42 | 2,477 | $91.8 | $181.5 | $68.0 | $88.7 |
| 123 | 2,398 | $98.5 | $180.6 | $68.4 | $89.1 |
| 456 | 2,400 | $93.6 | $170.5 | $68.6 | $88.6 |
| Mean | 2,425 | $94.7 | $177.6 | $68.3 | $88.8 |

So I expect roughly $95 clean MAE on new-city loads against $68 elsewhere: worse, but about half the baseline's error on the same rows.

**Price ranges.** I trained LightGBM quantile models for the 10th and 90th percentile. A good P10-P90 range should contain the actual price about 80% of the time. Raw coverage was 55%, and the misses were one-sided: 44% of actual prices landed above P90 and only 1% below P10. That is the same upward drift. Shifting both bounds by the level correction lifts coverage to 67% (average width $206). It is still short of 80%, so the ranges are also too narrow. I did not use them in the submission; in production I would recalibrate them each month on the latest data.

![0.62](reports/figures/mae_by_distance_band.png)

## 7. December chart

![1.0](scorer_results/candidate_december.png)

![0.8](reports/figures/december_vs_history.png)

The December file has no coordinates or market index, so I looked up the coordinates by city name from the training data and used each December date's average `market_index` across the Nov-Dec loads. Everything else goes through the same cleaning and feature code as training.

**What the curve says, in plain terms.** The December quote for this 360-mile Dry Van load moves in a weekly cycle between about $835 and $860, averaging $849. The movement comes from the market index: in the Nov-Dec data it peaks every Thursday and dips every Sunday, so quotes are highest mid-to-late week ($860 on Thursdays) and lowest on weekends ($835 on Sundays). Day of week on its own adds almost nothing to the model; the weekly shape belongs to the market. The level makes sense against this lane's own history: its 21 training loads ranged from $758 to $934, and October averaged $834. The market is much softer than in spring (index about 0.93 vs 1.30 in May), but from August to October prices held near normal despite the soft index, and the model follows that recent behaviour plus the 2% drift correction measured on October.

I checked for the usual failure signs: there are no spikes, the line is not flat, and the level sits inside the lane's history. One honest caveat: Christmas Day falls on a Thursday and gets one of the highest quotes, purely because its market index is high. The model knows nothing about holidays.

## 8. Limitations and next steps

- **Level drift is the main risk.** The model is anchored to the most recent months and a 2% correction. If prices fall in Nov-Dec in line with the soft index, as they did in January, it will over-predict. With live data I would re-measure the correction weekly, not monthly.
- **Short history.** Ten months contain only one cycle of each season, and no November or December. I cannot test holiday or year-end effects.
- **Tree count varies by fold** (1,093 down to 58 best iterations). I used the average, 468, rather than tuning it.
- **New cities**: about $95 MAE vs $68 elsewhere. Simple regional features (state or region averages) would probably help.
- **Price ranges are under-covered** (67% vs 80%). A monthly calibration step would fix the width.
- **Next steps**: monitor weekly MAE and bias on new loads against a threshold and retrain monthly; alert if `market_index` moves outside the training range; check every new feature month by month for the kind of regime flip `quote_signal` showed.
