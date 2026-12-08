"""Baseline: median rate-per-mile of the lane+equipment, times distance.

Unseen lanes fall back to the equipment median. It uses the strongest signal
in the data (rate vs distance, correlation 0.91) with no ML, so it is the
floor every later model must beat. Also holds the shared metric helpers.

Usage (from project root):
    python -m src.baseline
"""

import numpy as np
import pandas as pd

from src.config import OUTLIER_HIGH, OUTLIER_LOW
from src.data import clean, load_train, main_split


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """MAE, RMSE and MAPE (%) in one dict."""
    err = actual - predicted
    return {
        "MAE": err.abs().mean(),
        "RMSE": np.sqrt((err**2).mean()),
        "MAPE": (err.abs() / actual).mean() * 100,
    }


def build_rpm_lookups(train: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Median RPM per (lane, equipment) and per equipment.

    Rate per mile makes lanes of different lengths comparable, like quoting
    fuel per gallon instead of per tank.
    """
    rpm = train["posted_rate"] / train["distance"]
    lane_rpm = rpm.groupby([train["lane"], train["equipment"]]).median()
    equip_rpm = rpm.groupby(train["equipment"]).median()
    return lane_rpm, equip_rpm


def predict_baseline(
    df: pd.DataFrame, lane_rpm: pd.Series, equip_rpm: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Return (predicted rate, seen mask). seen = lane+equipment was in training."""
    keys = pd.MultiIndex.from_arrays([df["lane"], df["equipment"]])
    rpm = lane_rpm.reindex(keys).to_numpy()
    seen = ~np.isnan(rpm)
    rpm = np.where(seen, rpm, df["equipment"].map(equip_rpm).to_numpy())
    return (
        pd.Series(rpm * df["distance"].to_numpy(), index=df.index),
        pd.Series(seen, index=df.index),
    )


def flag_outliers(actual: pd.Series, baseline_pred: pd.Series) -> pd.Series:
    """Flag evaluation rows priced outside [0.5, 2] x the training lane median.

    The baseline prediction is the training lane median rate, so this is the
    same rule used to drop training outliers. Every model is scored on the
    same flagged rows.
    """
    ratio = actual / baseline_pred
    return (ratio < OUTLIER_LOW) | (ratio > OUTLIER_HIGH)


def baseline_reference(train: pd.DataFrame, evaluation: pd.DataFrame):
    """Return (baseline prediction, seen mask, outlier mask) for evaluation rows."""
    lane_rpm, equip_rpm = build_rpm_lookups(train)
    pred, seen = predict_baseline(evaluation, lane_rpm, equip_rpm)
    return pred, seen, flag_outliers(evaluation["posted_rate"], pred)


def evaluate(actual, predicted, outlier, seen) -> dict:
    """Headline (all rows) and clean metrics, plus clean MAE on seen/unseen lanes."""
    ok = ~outlier
    all_rows = compute_metrics(actual, predicted)
    clean_rows = compute_metrics(actual[ok], predicted[ok])
    return {
        "MAE": all_rows["MAE"],
        "RMSE": all_rows["RMSE"],
        "MAPE": all_rows["MAPE"],
        "MAE_clean": clean_rows["MAE"],
        "RMSE_clean": clean_rows["RMSE"],
        "MAPE_clean": clean_rows["MAPE"],
        "MAE_clean_seen": (actual - predicted)[ok & seen].abs().mean(),
        "MAE_clean_unseen": (actual - predicted)[ok & ~seen].abs().mean(),
        "bias_clean": (predicted - actual)[ok].mean(),
    }


def format_metrics(name: str, m: dict) -> str:
    return (
        f"{name:<28s} MAE ${m['MAE']:>4,.0f}  RMSE ${m['RMSE']:>4,.0f}  "
        f"MAPE {m['MAPE']:>4.1f}%  | clean: MAE ${m['MAE_clean']:>4,.0f}  "
        f"RMSE ${m['RMSE_clean']:>4,.0f}  MAPE {m['MAPE_clean']:>4.1f}%  "
        f"seen ${m['MAE_clean_seen']:>4,.0f}  unseen ${m['MAE_clean_unseen']:>4,.0f}  "
        f"bias ${m['bias_clean']:>+4,.0f}"
    )


def main() -> None:
    train, val = main_split(clean(load_train()))
    pred, seen, outlier = baseline_reference(train, val)

    print(f"Train Jan-Aug: {len(train):,} rows | Validate Sep-Oct: {len(val):,} rows")
    print(f"Sep-Oct outlier rows: {int(outlier.sum())} ({outlier.mean():.1%})")
    print(f"Sep-Oct rows on unseen lanes: {int((~seen).sum())} ({(~seen).mean():.1%})")
    print(format_metrics("Baseline", evaluate(val["posted_rate"], pred, outlier, seen)))


if __name__ == "__main__":
    main()
