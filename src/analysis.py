"""Error analysis, quote_signal regime check, new-city test and price ranges.

Error breakdowns, the new-city test and price ranges use the final model on
the main split (train Jan-Aug, validate Sep-Oct); the quote_signal and price
level tables use all Jan-Oct rows. Tables go to reports/results/, charts to
reports/figures/.
Run src.train first: the fold chart reads its output.

Usage (from project root):
    python -m src.analysis
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baseline import baseline_reference, build_rpm_lookups
from src.config import (
    DIST_LABELS,
    FIGURES_DIR,
    FOLDS,
    RESULTS_DIR,
    ROLLING_FOLDS_FILE,
    VAL_START,
)
from src.data import (
    clean,
    distance_band,
    drop_target_outliers,
    fold_split,
    load_train,
    load_validation,
    main_split,
)
from src.train import (
    FINAL_MODEL,
    LGBM_PARAMS,
    chosen_tree_count,
    fit_lgbm,
    fit_with_level_fix,
    predict_lgbm,
)

matplotlib.use("Agg")  # render straight to files; no display needed

NEW_CITY_COUNT = 8  # Nov-Dec has 8 cities never seen in training
NEW_CITY_SEEDS = [42, 123, 456]
QUANTILES = (0.10, 0.90)
QUANTILE_PARAMS = {**LGBM_PARAMS, "objective": "quantile"}

# Interval calibration: one stretch factor on the P10/P90 distances, tuned on
# October (models trained Jan-Sep) to reach 80% coverage, then checked on
# months it was not tuned on.
TARGET_COVERAGE = 0.80
CALIBRATION_MONTH = ("Oct", "2025-10-01", "2025-10-31")
CHECK_MONTHS = [("Aug", "2025-08-01", "2025-08-31"), ("Sep", "2025-09-01", "2025-09-30")]
WORST_LANE_MIN_LOADS = 5  # fewer clean loads than this and a lane's MAE is mostly luck

# Chart colours: fixed categorical order, recessive greys for text and grid
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def style_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def quote_signal_regimes(raw: pd.DataFrame, nov_dec: pd.DataFrame) -> pd.DataFrame:
    """Monthly correlation between quote_signal and the lane's typical price.

    Using the lane median RPM (from Jan-Oct training) as the price reference
    lets the same test run on Nov-Dec, which has no prices.
    """
    train = drop_target_outliers(raw)
    lane_rpm, _ = build_rpm_lookups(train)
    rows = pd.concat([raw, nov_dec])
    keys = pd.MultiIndex.from_arrays([rows["lane"], rows["equipment"]])
    rows = rows.assign(lane_rpm=lane_rpm.reindex(keys).to_numpy()).dropna(subset=["lane_rpm"])
    table = rows.groupby(rows["date"].dt.month).apply(
        lambda g: pd.Series({"n": len(g), "corr": g["quote_signal"].corr(g["lane_rpm"])}),
        include_groups=False,
    )
    table.index = [MONTHS[m - 1] for m in table.index]
    table["regime"] = np.select(
        [table["corr"] > 0.3, table["corr"] < -0.3], ["copies price", "inverted"], "unrelated"
    )
    return table


def price_level_by_month(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean market_index vs how expensive loads were relative to their lane.

    rel_price is the median of (rate per mile / lane median rate per mile), so
    1.00 means loads were priced like a typical day on their lane.
    """
    train = drop_target_outliers(raw)
    rpm = train["posted_rate"] / train["distance"]
    rel = rpm / rpm.groupby([train["lane"], train["equipment"]]).transform("median")
    month = train["date"].dt.month
    table = pd.DataFrame(
        {
            "market_index": train["market_index"].groupby(month).mean(),
            "rel_price": rel.groupby(month).median(),
            "median_rpm": rpm.groupby(month).median(),
        }
    )
    table.index = [MONTHS[m - 1] for m in table.index]
    return table.round(3)


def clean_mae_by(errors: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Load count, MAE and bias (mean predicted minus actual) per group."""
    grouped = errors.groupby(groups, observed=True)
    table = pd.DataFrame({"n": grouped.size(), "MAE": grouped.apply(lambda e: e.abs().mean())})
    table["bias"] = grouped.mean()
    return table.round(1)


def worst_lanes(val, err, train) -> pd.DataFrame:
    """Lanes with the highest clean MAE, among lanes with enough loads to judge."""
    train_loads = train.groupby(["lane", "equipment"]).size().rename("train_loads")
    stats = (
        err.abs()
        .groupby([val["lane"], val["equipment"]])
        .agg(val_loads="count", MAE="mean")
        .join(train_loads)
        .fillna({"train_loads": 0})
    )
    stats["distance"] = val.groupby(["lane", "equipment"])["distance"].mean()
    stats = stats[stats["val_loads"] >= WORST_LANE_MIN_LOADS]
    return stats.sort_values("MAE", ascending=False).head(10).round(1)


def error_analysis(val, pred, outlier, seen, train) -> dict:
    """Clean-row MAE broken down by equipment, distance, seen/unseen, lane, week."""
    ok = ~outlier
    v = val[ok]
    err = pred[ok] - v["posted_rate"]
    week = v["date"].dt.isocalendar().week.rename("iso_week")
    by_week = clean_mae_by(err, week)
    by_week["market_index"] = v["market_index"].groupby(week).mean().round(3)
    return {
        "equipment": clean_mae_by(err, v["equipment"]),
        "distance_band": clean_mae_by(err, distance_band(v)),
        "seen_lane": clean_mae_by(err, seen[ok].map({True: "seen", False: "unseen"})),
        "worst_lanes": worst_lanes(v, err, train),
        "week": by_week,
    }


def touches(df: pd.DataFrame, cities: set) -> pd.Series:
    return df["pickup"].isin(cities) | df["delivery"].isin(cities)


def new_city_test(raw: pd.DataFrame, trees: int) -> pd.DataFrame:
    """Hide 8 random cities from training and score Sep-Oct loads touching them.

    Estimates the error on the ~12% of Nov-Dec loads that involve a city the
    model has never seen. Repeated over 3 seeds because the result depends on
    which cities are drawn.
    """
    train, val = main_split(raw)
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    rows = []
    for seed in NEW_CITY_SEEDS:
        hidden = set(np.random.default_rng(seed).choice(cities, NEW_CITY_COUNT, replace=False))

        kept = train[~touches(train, hidden)]
        pred = predict_lgbm(fit_with_level_fix(kept, VAL_START, trees), val)
        base, _, outlier = baseline_reference(kept, val)
        new = touches(val, hidden) & ~outlier
        rest = ~touches(val, hidden) & ~outlier
        actual = val["posted_rate"]
        rows.append(
            {
                "seed": seed,
                "new_city_loads": int(new.sum()),
                "lgbm_new": (actual - pred)[new].abs().mean(),
                "baseline_new": (actual - base)[new].abs().mean(),
                "lgbm_rest": (actual - pred)[rest].abs().mean(),
                "baseline_rest": (actual - base)[rest].abs().mean(),
            }
        )
    table = pd.DataFrame(rows).set_index("seed")
    table.loc["mean"] = table.mean()
    return table.round(1)


def price_ranges(raw: pd.DataFrame, trees: int) -> pd.DataFrame:
    """P10/P90 quantile models: how often the actual rate lands inside the range.

    Shown raw and shifted by the point model's level correction, since both
    bounds suffer the same upward price drift.
    """
    train, val = main_split(raw)
    low, high = (
        predict_lgbm(fit_lgbm(train, trees, params={**QUANTILE_PARAMS, "alpha": q}), val)
        for q in QUANTILES
    )
    level = fit_with_level_fix(train, VAL_START, trees)["level"]
    _, _, outlier = baseline_reference(train, val)
    actual = val["posted_rate"]
    rows = {}
    for label, scale in [("raw", 1.0), ("level-corrected", level)]:
        lower, upper = np.minimum(low, high) * scale, np.maximum(low, high) * scale
        for subset, mask in [("all rows", actual.notna()), ("clean rows", ~outlier)]:
            a, lo, hi = actual[mask], lower[mask], upper[mask]
            rows[f"{label}, {subset}"] = {
                "coverage_pct": ((a >= lo) & (a <= hi)).mean() * 100,
                "below_p10_pct": (a < lo).mean() * 100,
                "above_p90_pct": (a > hi).mean() * 100,
                "avg_width": (hi - lo).mean(),
            }
    return pd.DataFrame(rows).T.round(1)


def month_intervals(raw: pd.DataFrame, eval_start: str, eval_end: str, trees: int):
    """Actual, point, P10 and P90 for one month, from models trained on all months before it.

    The quantile bounds get the point model's level correction, since both
    suffer the same upward price drift.
    """
    train, month = fold_split(raw, eval_start, eval_end)
    point_fit = fit_with_level_fix(train, eval_start, trees)
    low, high = (
        predict_lgbm(
            {
                **fit_lgbm(train, trees, params={**QUANTILE_PARAMS, "alpha": q}),
                "level": point_fit["level"],
            },
            month,
        )
        for q in QUANTILES
    )
    return (
        month["posted_rate"],
        predict_lgbm(point_fit, month),
        np.minimum(low, high),
        np.maximum(low, high),
    )


def calibration_scale(actual, point, low, high) -> float:
    """Smallest stretch of the P10/P90 distances that covers 80% of these loads.

    For each load, how much the distance on its side of the point prediction
    would have to grow to reach the actual price; the 80th percentile of that
    is the factor. Distances are floored at $1 so a bound sitting on the point
    prediction cannot divide by zero.
    """
    needed = np.where(
        actual < point,
        (point - actual) / (point - low).clip(lower=1.0),
        (actual - point) / (high - point).clip(lower=1.0),
    )
    return float(np.quantile(needed, TARGET_COVERAGE))


def interval_coverage(actual, point, low, high, scale: float) -> dict:
    lower = point - scale * (point - low)
    upper = point + scale * (high - point)
    return {
        "coverage_pct": ((actual >= lower) & (actual <= upper)).mean() * 100,
        "avg_width": (upper - lower).mean(),
    }


def calibrated_ranges(raw: pd.DataFrame, trees: int) -> pd.DataFrame:
    """Coverage before and after calibration, on the tuning month and on unseen months."""
    months = [CALIBRATION_MONTH, *CHECK_MONTHS]
    parts = {label: month_intervals(raw, start, end, trees) for label, start, end in months}
    tuned_on = CALIBRATION_MONTH[0]
    scale = calibration_scale(*parts[tuned_on])
    rows = {}
    for label, month_parts in parts.items():
        raw_cov = interval_coverage(*month_parts, scale=1.0)
        cal_cov = interval_coverage(*month_parts, scale=scale)
        rows[f"{label} ({'tuned on' if label == tuned_on else 'not tuned on'})"] = {
            "scale": scale,
            "raw_coverage_pct": raw_cov["coverage_pct"],
            "raw_avg_width": raw_cov["avg_width"],
            "calibrated_coverage_pct": cal_cov["coverage_pct"],
            "calibrated_avg_width": cal_cov["avg_width"],
        }
    return pd.DataFrame(rows).T.round(2)


def plot_rolling_folds(folds: pd.DataFrame) -> None:
    order = [f[0] for f in FOLDS]
    models = [("Baseline", ORANGE), (FINAL_MODEL, BLUE), ("LGBM + quote_signal", AQUA)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x, width = np.arange(len(order)), 0.26
    for i, (name, colour) in enumerate(models):
        mae = folds[folds["model"] == name].set_index("fold").loc[order, "MAE_clean"]
        bars = ax.bar(x + (i - 1) * width, mae, width * 0.92, color=colour, label=name)
        ax.bar_label(bars, fmt="$%.0f", fontsize=7.5, color=TEXT, padding=2)
    ax.set_xticks(x, [f"{m}\n(train on months before)" for m in order], fontsize=8.5)
    ax.set_ylabel("Clean MAE ($)", color=TEXT)
    ax.set_title(
        "Rolling monthly folds: August is the Nov-Dec look-alike",
        loc="left",
        fontsize=11,
        color=TEXT,
    )
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    ax.set_ylim(0, folds["MAE_clean"].max() * 1.25)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rolling_folds.png", dpi=160)
    plt.close(fig)


def plot_distance_bands(val, pred, base, outlier) -> None:
    ok = ~outlier
    bands = distance_band(val)[ok]
    actual = val["posted_rate"][ok]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x, width = np.arange(len(DIST_LABELS)), 0.38
    for i, (name, p, colour) in enumerate(
        [("Baseline", base, ORANGE), ("Final LightGBM", pred, BLUE)]
    ):
        mae = (actual - p[ok]).abs().groupby(bands, observed=True).mean()
        bars = ax.bar(x + (i - 0.5) * width, mae, width * 0.92, color=colour, label=name)
        ax.bar_label(bars, fmt="$%.0f", fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(x, [f"{b} mi" for b in DIST_LABELS])
    ax.set_ylabel("Clean MAE ($)", color=TEXT)
    ax.set_title("Error grows with haul length (Sep-Oct)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8.5)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mae_by_distance_band.png", dpi=160)
    plt.close(fig)


def plot_weekly(val, pred, base, outlier) -> None:
    ok = ~outlier
    week = val["date"].dt.isocalendar().week[ok]
    actual = val["posted_rate"][ok]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, p, colour in [("Baseline", base, ORANGE), ("Final LightGBM", pred, BLUE)]:
        mae = (actual - p[ok]).abs().groupby(week).mean()
        ax.plot(
            mae.index, mae.values, color=colour, linewidth=2, marker="o", markersize=5, label=name
        )
    ax.set_xlabel("ISO week of 2025 (Sep-Oct)", color=TEXT)
    ax.set_ylabel("Clean MAE ($)", color=TEXT)
    ax.set_title("Weekly error on the Sep-Oct hold-out", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_ylim(bottom=0)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mae_by_week.png", dpi=160)
    plt.close(fig)


def save_table(table: pd.DataFrame, name: str, title: str) -> None:
    print(f"\n{title}")
    print(table.to_string())
    table.to_csv(RESULTS_DIR / f"{name}.csv")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = clean(load_train())

    save_table(
        quote_signal_regimes(raw, clean(load_validation())),
        "quote_signal_regimes",
        "corr(quote_signal, lane median RPM) by month",
    )

    save_table(
        price_level_by_month(raw),
        "price_level_by_month",
        "Market index vs price level relative to the lane, by month",
    )

    trees = chosen_tree_count()
    train, val = main_split(raw)
    pred = predict_lgbm(fit_with_level_fix(train, VAL_START, trees), val)
    base, seen, outlier = baseline_reference(train, val)

    titles = {
        "equipment": "Clean MAE by equipment",
        "distance_band": "Clean MAE by distance band (miles)",
        "seen_lane": "Clean MAE, lane seen vs unseen in training",
        "worst_lanes": f"10 worst lanes (at least {WORST_LANE_MIN_LOADS} clean Sep-Oct loads)",
        "week": "Clean MAE by ISO week",
    }
    for name, table in error_analysis(val, pred, outlier, seen, train).items():
        save_table(table, f"errors_by_{name}", titles[name])

    plot_rolling_folds(pd.read_csv(ROLLING_FOLDS_FILE))
    plot_distance_bands(val, pred, base, outlier)
    plot_weekly(val, pred, base, outlier)
    print(f"\nCharts saved to {FIGURES_DIR}")

    save_table(
        new_city_test(raw, trees),
        "new_city_test",
        f"New-city test: {NEW_CITY_COUNT} cities hidden, clean MAE ($)",
    )
    save_table(price_ranges(raw, trees), "price_ranges", "P10-P90 price ranges on Sep-Oct")
    save_table(
        calibrated_ranges(raw, trees),
        "calibrated_ranges",
        "P10-P90 ranges calibrated on October to 80% coverage (all rows)",
    )


if __name__ == "__main__":
    main()
