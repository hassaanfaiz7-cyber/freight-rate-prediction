"""Load and clean the freight data.

Single source of truth for cleaning and splitting; every script imports from here.
Cleaning order: fix negative weights, add lane key, impute missing values,
flag distance anomalies. Target outliers are dropped from training rows only.
"""

import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_FILE,
    DIST_RATIO_THRESHOLD,
    OUTLIER_HIGH,
    OUTLIER_LOW,
    TRAIN_END,
    TRAIN_FILE,
    VAL_START,
    VALID_FILE,
)

EARTH_RADIUS_MI = 3958.8
LATLON_COLS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_FILE, parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    return pd.read_csv(VALID_FILE, parse_dates=["date"])


def load_december() -> pd.DataFrame:
    return pd.read_csv(DECEMBER_FILE, parse_dates=["date"])


def haversine_miles(df: pd.DataFrame) -> pd.Series:
    """Straight-line distance between pickup and delivery coordinates."""
    la1, lo1, la2, lo2 = [np.radians(df[c]) for c in LATLON_COLS]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def fix_negative_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Take abs() of weight.

    Negative weights look like sign errors: the rate per mile on those rows
    matches normal rows, so the load happened and only the sign is wrong.
    """
    df = df.copy()
    df["weight"] = df["weight"].abs()
    return df


def add_lane(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lane"] = df["pickup"] + "->" + df["delivery"]
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing weight (global median) and market_index (same-day median).

    market_index moves day to day with the market, so the median of other loads
    on the same date is a much better guess than a yearly average.
    """
    df = df.copy()
    df["weight"] = df["weight"].fillna(df["weight"].median())
    daily = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(daily).fillna(df["market_index"].median())
    return df


def flag_distance_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rows whose road distance is far longer than the straight line.

    Flagged rather than dropped: most are short, real lanes with winding roads.
    """
    df = df.copy()
    df["dist_anomaly"] = df["distance"] / haversine_miles(df) > DIST_RATIO_THRESHOLD
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every cleaning step that is safe for any split (no row removal)."""
    df = fix_negative_weights(df)
    df = add_lane(df)
    df = impute_missing(df)
    return flag_distance_anomalies(df)


def drop_target_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows priced above 2x or below 0.5x their lane+equipment median.

    Call on training rows only; medians come from the rows passed in.
    """
    lane_median = df.groupby(["lane", "equipment"])["posted_rate"].transform("median")
    ratio = df["posted_rate"] / lane_median
    keep = ratio.between(OUTLIER_LOW, OUTLIER_HIGH)
    print(f"Dropped {int((~keep).sum())} target outliers from {len(df):,} training rows")
    return df[keep].copy()


def main_split(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (Jan-Aug training rows without outliers, Sep-Oct rows with outliers).

    Splitting before dropping outliers keeps the Sep-Oct error honest.
    """
    train = drop_target_outliers(raw[raw["date"] <= TRAIN_END])
    val = raw[raw["date"] >= VAL_START].copy()
    return train, val


def fold_split(raw: pd.DataFrame, grad_end, es_start, eval_start, eval_end):
    """Return (gradient rows, early-stop rows, eval rows) for one rolling fold.

    Outliers are dropped from everything before the eval month; the eval month
    keeps them.
    """
    before = drop_target_outliers(raw[raw["date"] < eval_start])
    grad = before[before["date"] <= grad_end]
    es = before[before["date"] >= es_start]
    evaluation = raw[raw["date"].between(eval_start, eval_end)].copy()
    return grad, es, evaluation
