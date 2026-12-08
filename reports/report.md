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

**The first version of the outlier rule had a hole.** I compared each load with its lane median. On a lane with only one or two loads, that median *is* the bad load (or the average of a good and a bad one), so obvious errors survived. My first final run predicted up to $16,102 for one load. I fixed the rule: lanes with fewer than 3 loads are compared with loads of the same equipment and distance band instead. The maximum prediction dropped to $7,248, in line with the longest Reefer hauls. Training cleaning and evaluation flagging use the same function, so they cannot disagree.

## 3. Validation and split approach

**Why a time-based split.** The model will be used on loads that happen after everything it has seen. A random split would mix future loads into training: the model would learn September's prices and be "tested" on other September loads. That flatters the score in two ways. First, the lane price encodings would already contain the test period's prices. Second, the market regime would never change between train and test, which is the hardest part of the real problem. I want the validation to fail in the same way production will fail.

**Main split.** Train on January-August, validate on September-October (9,523 loads). This copies the real setup: 8-10 months of history, then predict the next two months. Target encodings (lane and city average prices) are computed from the training months only. There is **no early stopping** anywhere: the number of trees is fixed (see below), so no validation month is used to decide when to stop training.

**Rolling monthly folds.** One split is one sample. I also score four folds where each month from July to October is predicted by a model trained on all months before it. This shows whether a result is stable or a one-month accident.

**August as a regime check.** `quote_signal` turned out to behave differently month by month (Section 4). In August it is unrelated to price, which is exactly how it behaves in November and December. So the August fold is my best stand-in for the real submission, and I treat "does it work in August?" as a gate, not just an average.

**Metric.** The scoring metric is not disclosed, so I report MAE (dollars off per load, my headline because it is easy to explain and robust), RMSE (punishes big misses) and MAPE (percent off). All are reported on all rows and on clean rows, and split into lanes seen vs unseen in training.

![0.92](reports/figures/rolling_folds.png)

| Model | Jul | Aug | Sep | Oct | Average |
|---|---|---|---|---|---|
| Baseline: lane median $/mile x distance | $105 | $92 | $89 | $83 | $92 |
| LightGBM final | $72 | $51 | $64 | $61 | $62 |
| LightGBM + quote_signal | $39 | $102 | $62 | $54 | $64 |
| LightGBM without level correction | $46 | $58 | $96 | $56 | $64 |

*Rolling folds, clean-row MAE, 200 trees. On all rows the final model averages $116 vs $146 for the baseline.*

**Two problems the folds exposed, and the fixes.**

- **Price level drift.** In January the market index averaged 0.93 and prices sat 4% below their lane's typical level. In September the index was even lower (0.89), yet prices were right at their lane's typical level. Prices drifted upward over the year (median $/mile $2.03 in January, $2.16 in October). A tree cannot extrapolate a trend, so without a fix every fold under-predicted, by $4 (July) to $91 (September) per load. Two simple fixes: (1) **recency weights**: a load's training weight halves every 90 days back, so recent months count most (picked once, not tuned); (2) a **last-month level correction**: multiply predictions by the median actual/predicted ratio on the last training month, as predicted by a separate model trained only on the months before it. This is what a pricing desk does when it checks last month's quotes against what loads actually paid. The month it is measured on is always before the evaluated month and never seen by the model that measures it: June for the July fold, July for August, August for September, September for October, and October (with a January-September model) for the final model. The factor ranged from 1.006 to 1.039 across folds; for the final model it is 1.020. The evidence for it is modest: it helps in August ($51 vs $58) and September ($64 vs $96) but hurts in July ($72 vs $46) and October ($61 vs $56), where it overshoots (bias +$66 and +$53), for an average of $62 vs $64. I kept it because it wins on average and in August, the Nov-Dec look-alike.
- **A fixed tree count, chosen once.** I tried 200, 400, 600, 800 and 1,000 trees on the four folds and kept the best average clean MAE: 200 trees ($62.0, against $62.5 to $63.5 for the larger counts). The final model is retrained on all January-October data with 200 trees. Nothing from November-December is used to choose anything.

## 4. The quote_signal finding

At first `quote_signal` looked like the best feature I had. In my first model, adding it cut September-October clean MAE by about 40%. But its overall correlation with price was close to zero, which did not fit. So I measured the correlation month by month, between `quote_signal` and each lane's typical price (this works for Nov-Dec too, where prices are unknown):

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Correlation | +0.95 | +0.96 | +0.96 | -0.96 | -0.96 | +0.96 | -0.96 | -0.03 | +0.97 | -0.96 | +0.00 | -0.02 |
| Behaviour | copies | copies | copies | inverted | inverted | copies | inverted | unrelated | copies | inverted | unrelated | unrelated |

In some months the signal is a near-copy of the price, in others it is a mirror image, and in August, November and December it is noise. The positive and negative months cancel out, which is why the overall correlation looked like zero. The model learned month-specific rules that do not carry over.

This is not classic target leakage: the value is available at quote time. It is a **non-stationary feature**: its relationship to price changes from month to month. The rolling folds show the damage. With `quote_signal`, the model is excellent in some "copy" and "inverted" months (July $39) but the **worst model of all in August, at $102 vs $92 for the plain baseline**. Since November and December behave like August, I dropped it. Its September-October win was real on paper and would have vanished in production.

## 5. Model choice and results

**Model.** LightGBM predicting rate per mile, times distance. Features: distance (and its log), straight-line distance and road/straight ratio, coordinates, equipment, weight, day of week, `market_index`, and smoothed average rate per mile for the lane, the pickup city and the delivery city (computed from training rows only; an unseen lane falls back to the equipment average and an unseen city to the overall average). There are deliberately **no month or day-of-year features**: November and December never appear in training, so a tree has nothing to learn for those values, and `market_index` carries the time signal instead.

Why LightGBM: the relationships are non-linear (short hauls cost more per mile, equipment premiums differ by region), the data is tabular and mid-sized, and gradient boosting handles mixed features and missing values with little tuning. I kept one fixed, ordinary parameter set and did no hyperparameter search.

| Model | MAE all | RMSE all | MAPE all | MAE clean | RMSE clean | MAPE clean | Seen | Unseen |
|---|---|---|---|---|---|---|---|---|
| Baseline | $144 | $643 | 6.2% | $88 | $134 | 3.7% | $82 | $183 |
| LightGBM, no level correction | $139 | $642 | 6.0% | $84 | $115 | 3.6% | $84 | $84 |
| LightGBM, unweighted | $117 | $636 | 5.1% | $62 | $91 | 2.6% | $60 | $85 |
| LightGBM, log-rate target | $108 | $633 | 4.8% | $52 | $79 | 2.3% | $52 | $63 |
| **LightGBM final** | **$110** | **$634** | **4.8%** | **$54** | **$82** | **2.3%** | **$52** | **$87** |

*Main split: train January-August, validate September-October. Baseline = lane median $/mile x distance. Seen/unseen = clean-row MAE on lanes seen or not seen in training. 144 of 9,523 rows (1.5%) are outliers; 588 rows are on lanes not seen in training.*

The final model cuts clean MAE by 39% and all-rows MAE by 24% against the baseline on the main split, and by 33% (clean) and 21% (all rows) on the rolling-fold average. RMSE on all rows barely moves for any model ($634 vs $643): it is dominated by the 1.5% of outlier rows, which no model can predict. Recency weighting wins on this split ($54 vs $62 unweighted) but ties on the fold average ($62 vs $62). The log-rate target is level with the final model here ($52 vs $54); I kept the rate-per-mile target from the plan and did not run log-rate on the folds. The most important features are the lane's average price (37% of gain), straight-line distance (26%) and distance (18%), then `market_index` (4%).

## 6. Error analysis, new cities and price ranges

All on the September-October hold-out, final model, clean rows.

- **By equipment**: Dry Van $43, Reefer $66, Flatbed $70.5. Reefer and Flatbed cost more per mile and have fewer loads per lane, so their averages are noisier.
- **By distance**: under 300 mi $15, 300-700 $28, 700-1,500 $48, over 1,500 $96. Dollar error grows with the size of the bill. LightGBM beats the baseline in every band, most on long hauls ($96 vs $163), where lanes are sparse.
- **Seen vs unseen lanes**: $52 vs $87. Without lane history the model leans on distance, coordinates and city averages, and still does about twice as well as the baseline's fallback ($183).
- **Worst lanes** (at least 5 loads, so one bad load cannot top the list): all long-haul, mostly Dry Van to or from Phoenix and Bakersfield, with only 4-17 training loads. The worst is Montgomery to Phoenix at $165. Long distance multiplies any per-mile error, and few loads make the lane average unreliable.
- **By week**: error peaks in weeks 38-39 ($67, $91), the two weeks with the softest market index (0.89, 0.87). This is where the level drift bites hardest (bias -$86.5 in week 39). October settles at $42-47.

**New-city test.** To estimate error on the 12% of Nov-Dec loads that touch a new city, I hid 8 random cities from training (every load touching them removed), retrained, and scored September-October loads touching those cities. I repeated this with 3 seeds:

| Seed | New-city loads | LightGBM, new-city loads | Baseline, new-city loads | LightGBM, other loads | Baseline, other loads |
|---|---|---|---|---|---|
| 42 | 2,477 | $85.3 | $181.5 | $53.6 | $88.7 |
| 123 | 2,398 | $93.6 | $180.6 | $54.0 | $89.1 |
| 456 | 2,400 | $85.2 | $170.5 | $54.2 | $88.6 |
| Mean | 2,425 | $88.0 | $177.6 | $53.9 | $88.8 |

So I expect roughly $88 clean MAE on new-city loads against $54 elsewhere: worse, but about half the baseline's error on the same rows.

**Price ranges.** I trained LightGBM quantile models for the 10th and 90th percentile. A good P10-P90 range should contain the actual price about 80% of the time. Raw coverage was 45%, and the misses were one-sided: 53% of actual prices landed above P90 and only 2% below P10. That is the same upward drift. Shifting both bounds by the level correction lifts coverage to 69% (average width $143). It is still short of 80%, so the ranges are also too narrow. As an extra (not used in the submission), I calibrated them: one factor stretches the distance from the point prediction to each bound, chosen on October (models trained January-September) so that 80% of October loads fall inside. The factor is 1.47. On months it was not tuned on, coverage is 81.2% in August (raw 67.6%) and 81.8% in September (raw 67.2%), each predicted by models trained on the months before. The cost is wider ranges: about $197-226 on average instead of $134-154.

![0.62](reports/figures/mae_by_distance_band.png)

## 7. December chart

![1.0](scorer_results/candidate_december.png)

![0.8](reports/figures/december_vs_history.png)

The December file has no coordinates or market index, so I looked up the coordinates by city name from the training data and used each December date's average `market_index` across the Nov-Dec loads. Everything else goes through the same cleaning and feature code as training.

**What the curve says, in plain terms.** The December quote for this 360-mile Dry Van load moves in a weekly cycle between about $835 and $855, averaging $846. The movement comes from the market index: in the Nov-Dec data it peaks every Thursday and dips every Sunday, so quotes are highest mid-to-late week ($855 on Thursdays) and lowest on weekends ($835 on Sundays). Day of week on its own adds almost nothing to the model; the weekly shape belongs to the market. The level makes sense against this lane's own history: its 21 training loads ranged from $758 to $934, and October averaged $834. The market is much softer than in spring (index about 0.93 vs 1.30 in May), but from August to October prices held near normal despite the soft index, and the model follows that recent behaviour plus the 2% drift correction measured on October.

I checked for the usual failure signs: there are no spikes, the line is not flat, and the level sits inside the lane's history. One honest caveat: Christmas Day falls on a Thursday and gets one of the highest quotes, purely because its market index is high. The model knows nothing about holidays.

## 8. Limitations and next steps

- **Level drift is the main risk.** The model is anchored to the most recent months and a 2% correction, and the evidence for that correction is modest (it helped in two folds and hurt in two). If prices fall in Nov-Dec in line with the soft index, as they did in January, it will over-predict. With live data I would re-measure the correction weekly, not monthly.
- **Short history.** Ten months contain only one cycle of each season, and no November or December. I cannot test holiday or year-end effects.
- **Tree count**: 200 was the smallest count I tried and the best, so slightly fewer trees might be better still. It was chosen on the same folds I report, so the fold numbers are a little optimistic.
- **New cities**: about $88 MAE vs $54 elsewhere. Simple regional features (state or region averages) would probably help.
- **Price ranges** need the calibration step to reach 80% coverage (factor 1.47, tuned on October). In production I would re-tune it monthly.
- **Next steps**: monitor weekly MAE and bias on new loads against a threshold and retrain monthly; alert if `market_index` moves outside the training range; check every new feature month by month for the kind of regime flip `quote_signal` showed.
