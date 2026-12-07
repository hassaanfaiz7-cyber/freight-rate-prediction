"""Baseline model: median rate-per-mile per lane+equipment, multiplied by distance.

For lanes not seen during training, falls back to the equipment-level median RPM.
This is the simplest model that exploits the strong distance→rate correlation
(ρ=0.91) without any ML machinery—it sets the floor every later model must beat.

Usage (from project root):
    python -m src.baseline
"""

import numpy as np
import pandas as pd

from src.config import TRAIN_END, VAL_START
from src.data import (
    apply_base_cleaning,
    drop_target_outliers,
    load_train,
)

# ── metrics ──────────────────────────────────────────────────────────────────


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """Return MAE, RMSE, and MAPE."""
    err = actual - predicted
    mae = err.abs().mean()
    rmse = np.sqrt((err**2).mean())
    # MAPE: average absolute percentage error—intuitive ("off by X% on average")
    mape = (err.abs() / actual).mean() * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE%": mape}


def print_metrics(label: str, actual: pd.Series, predicted: pd.Series) -> None:
    m = compute_metrics(actual, predicted)
    print(
        f"  {label:<30s}  "
        f"MAE=${m['MAE']:>7,.0f}  "
        f"RMSE=${m['RMSE']:>7,.0f}  "
        f"MAPE={m['MAPE%']:>5.1f}%  "
        f"n={len(actual):,}"
    )


# ── lookup tables ─────────────────────────────────────────────────────────────


def build_rpm_lookups(train: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (lane_rpm, equip_rpm): median RPM indexed by (lane, equipment) and equipment.

    Rate-per-mile removes the distance effect so medians are comparable across
    different-length lanes—like quoting per gallon instead of total fuel cost.
    """
    rpm = train["posted_rate"] / train["distance"]
    lane_rpm = train.groupby(["lane", "equipment"]).apply(
        lambda g: (g["posted_rate"] / g["distance"]).median(), include_groups=False
    )
    equip_rpm = rpm.groupby(train["equipment"]).median()
    return lane_rpm, equip_rpm


# ── prediction ────────────────────────────────────────────────────────────────


def predict_baseline(
    df: pd.DataFrame,
    lane_rpm: pd.Series,
    equip_rpm: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Predict rate = RPM estimate × distance.  Returns (predictions, seen_mask).

    seen_mask is True for rows whose lane+equipment appeared in the training set.
    Unseen rows use the equipment-level median—a reasonable floor price.
    """
    df = df.copy()
    # MultiIndex lookup: (lane, equipment) → median RPM
    mi = pd.MultiIndex.from_arrays([df["lane"], df["equipment"]])
    pred_rpm = lane_rpm.reindex(mi).values

    seen = ~pd.isna(pred_rpm)

    # Fill unseen lanes with equipment median (fallback)
    fallback = df["equipment"].map(equip_rpm).values
    pred_rpm = np.where(seen, pred_rpm, fallback)

    predictions = pd.Series(pred_rpm * df["distance"].values, index=df.index)
    return predictions, pd.Series(seen, index=df.index)


# ── outlier flagging ─────────────────────────────────────────────────────────


def flag_val_outliers(
    actual: pd.Series,
    predicted: pd.Series,
    low: float = 0.5,
    high: float = 2.0,
) -> pd.Series:
    """Flag validation rows whose actual rate is >2× or <0.5× the baseline prediction.

    The baseline prediction equals the training lane (or equipment) median rate,
    so this ratio is exactly the same test used to drop outliers from training.
    Using predictions as the reference avoids recomputing medians and works for
    both seen and unseen lanes in one step.
    """
    ratio = actual / predicted
    return (ratio < low) | (ratio > high)


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    print("Loading and cleaning data...")
    raw = apply_base_cleaning(load_train())

    # Split BEFORE dropping outliers so Sep-Oct validation keeps its outlier rows.
    # Dropping them from validation would make our error metrics look artificially good.
    train_raw = raw[raw["date"] <= TRAIN_END].copy()   # Jan-Aug (8 months → ~38,400 rows)
    val = raw[raw["date"] >= VAL_START].copy()          # Sep-Oct (2 months → ~9,600 rows)

    train = drop_target_outliers(train_raw)             # Clean training set
    print(f"  Train (Jan-Aug): {len(train):,} rows after outlier removal")
    print(f"  Val  (Sep-Oct):  {len(val):,} rows (outliers kept for honest scoring)")

    print("\nBuilding RPM lookup tables...")
    lane_rpm, equip_rpm = build_rpm_lookups(train)
    print(f"  Unique lane+equipment combinations: {len(lane_rpm):,}")
    print(f"  Equipment RPM fallbacks: {equip_rpm.round(3).to_dict()}")

    preds, seen = predict_baseline(val, lane_rpm, equip_rpm)
    unseen = ~seen

    # Flag val rows whose actual rate deviates >2× from the training reference.
    # The baseline prediction IS the training reference, so actual/pred gives the ratio.
    outlier = flag_val_outliers(val["posted_rate"], preds)
    clean = ~outlier

    print(f"\nOutlier rows in Sep-Oct validation (actual/pred outside [0.5, 2.0]):")
    print(f"  Seen   lanes — outlier: {(seen & outlier).sum():,}   clean: {(seen & clean).sum():,}")
    print(f"  Unseen lanes — outlier: {(unseen & outlier).sum():,}   clean: {(unseen & clean).sum():,}")
    print(f"  Total outliers: {outlier.sum():,} ({outlier.mean() * 100:.1f}% of val)")

    # ── Headline metrics (all rows, including outliers) ──
    print("\nHeadline metrics — all rows (outliers included, as in production):")
    print_metrics("Overall", val["posted_rate"], preds)
    print_metrics("  Seen lanes", val.loc[seen, "posted_rate"], preds[seen])
    if unseen.sum() > 0:
        print_metrics("  Unseen lanes (fallback)", val.loc[unseen, "posted_rate"], preds[unseen])

    # ── Clean-only metrics (excluding outlier rows) ──
    print("\nClean-only metrics — outlier rows excluded:")
    print_metrics("Overall (clean)", val.loc[clean, "posted_rate"], preds[clean])
    print_metrics("  Seen lanes (clean)", val.loc[seen & clean, "posted_rate"], preds[seen & clean])
    if (unseen & clean).sum() > 0:
        print_metrics("  Unseen (clean)", val.loc[unseen & clean, "posted_rate"], preds[unseen & clean])

    print(f"\n  Unseen-lane rows: {unseen.sum():,} ({unseen.mean() * 100:.1f}% of val)")


if __name__ == "__main__":
    main()
