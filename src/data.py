"""Load and clean the freight data.

All other modules import from here so cleaning logic stays in one place.
Cleaning steps (in order):
  1. Fix negative weights (sign errors, not impossible loads)
  2. Add lane column (pickup->delivery string key)
  3. Impute missing weight and market_index
  4. Flag distance anomalies (road/straight-line ratio > threshold)
  5. Optionally drop target outliers (training only)
"""

import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_FILE,
    DIST_RATIO_THRESHOLD,
    OUTLIER_HIGH,
    OUTLIER_LOW,
    TRAIN_FILE,
    VALID_FILE,
)

EARTH_RADIUS_MI = 3958.8


def load_train() -> pd.DataFrame:
    """Load train-test.csv with dates parsed."""
    return pd.read_csv(TRAIN_FILE, parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    """Load validation.csv with dates parsed."""
    return pd.read_csv(VALID_FILE, parse_dates=["date"])


def load_december() -> pd.DataFrame:
    """Load december-chart-inputs.csv with dates parsed."""
    return pd.read_csv(DECEMBER_FILE, parse_dates=["date"])


def fix_negative_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Replace negative weights with their absolute value.

    Negative values look like sign errors at data entry: the RPM on those rows
    matches normal rows, so the load happened but the weight sign was flipped.
    """
    df = df.copy()
    df["weight"] = df["weight"].abs()
    return df


def add_lane(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'lane' column = 'Pickup->Delivery' for grouping and lookups."""
    df = df.copy()
    df["lane"] = df["pickup"] + "->" + df["delivery"]
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing weight and market_index with their medians.

    Weight: global median (~27k lb). Missing at random, low rate (~0.6%).
    market_index: per-month median first so the seasonal shape is preserved,
    then global median as a fallback for edge months.
    """
    df = df.copy()

    if df["weight"].isna().any():
        df["weight"] = df["weight"].fillna(df["weight"].median())

    if "market_index" in df.columns and df["market_index"].isna().any():
        monthly_med = df.groupby(df["date"].dt.month)["market_index"].transform("median")
        global_med = df["market_index"].median()
        df["market_index"] = df["market_index"].fillna(monthly_med).fillna(global_med)

    return df


def flag_distance_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Add a boolean 'dist_anomaly' flag for road/straight-line ratio > threshold.

    We flag but don't drop: tree models handle outlier inputs without help, and
    dropping would remove real lanes. The flag lets a model learn a correction.
    Rows without lat/lon (december inputs) get flag=False.
    """
    df = df.copy()
    lat_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

    if not all(c in df.columns for c in lat_cols):
        df["dist_anomaly"] = False
        return df

    la1, lo1, la2, lo2 = [np.radians(df[c]) for c in lat_cols]
    a = (
        np.sin((la2 - la1) / 2) ** 2
        + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    )
    straight = 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))
    df["dist_anomaly"] = (df["distance"] / straight) > DIST_RATIO_THRESHOLD
    return df


def drop_target_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows where rate is more than 2× or less than 0.5× the lane+equipment median.

    Call this on the TRAINING split only. Keeping these rows in validation
    scoring means the reported error reflects real-world noise, not clean data.
    Lane medians are computed within df, so only pass the training portion.
    """
    lane_med = df.groupby(["lane", "equipment"])["posted_rate"].transform("median")
    ratio = df["posted_rate"] / lane_med
    mask = (ratio >= OUTLIER_LOW) & (ratio <= OUTLIER_HIGH)
    n_dropped = int((~mask).sum())
    print(f"  drop_target_outliers: removed {n_dropped} rows ({n_dropped / len(df) * 100:.1f}%)")
    return df[mask].copy()


def apply_base_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps that are safe across any split.

    Does NOT drop outliers—call drop_target_outliers() separately on the
    training portion so validation rows are scored with their outliers intact.
    """
    df = fix_negative_weights(df)
    df = add_lane(df)
    df = impute_missing(df)
    df = flag_distance_anomalies(df)
    return df


def clean_train(df: pd.DataFrame, drop_outliers: bool = True) -> pd.DataFrame:
    """Full cleaning pipeline for the Jan-Oct training file."""
    df = apply_base_cleaning(df)
    if drop_outliers:
        df = drop_target_outliers(df)
    return df


def clean_validation(df: pd.DataFrame) -> pd.DataFrame:
    """Clean validation.csv—same transforms as train, without outlier dropping."""
    return apply_base_cleaning(df)
