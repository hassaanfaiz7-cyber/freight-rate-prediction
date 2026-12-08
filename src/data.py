"""Load and clean the freight data; the single place for cleaning and date splits.

Input: raw CSVs in data/. Output: cleaned loads and train/evaluation splits.
Price outliers are dropped from training rows only and kept in evaluation, so errors stay honest.
"""

import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_FILE,
    DIST_BINS,
    DIST_LABELS,
    DIST_RATIO_THRESHOLD,
    MIN_LANE_LOADS,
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


def distance_band(df: pd.DataFrame) -> pd.Series:
    return pd.cut(df["distance"], DIST_BINS, labels=DIST_LABELS)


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


def reference_rpm(train: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """Typical rate per mile for each row, learned from training rows.

    Lane median when the lane+equipment has at least MIN_LANE_LOADS training
    loads, otherwise the median of the same equipment and distance band.
    """
    rpm = train["posted_rate"] / train["distance"]
    lane_stats = rpm.groupby([train["lane"], train["equipment"]]).agg(["median", "count"])
    band_median = rpm.groupby([train["equipment"], distance_band(train)], observed=True).median()

    lane_keys = pd.MultiIndex.from_arrays([rows["lane"], rows["equipment"]])
    lane = lane_stats.reindex(lane_keys)
    band_keys = pd.MultiIndex.from_arrays([rows["equipment"], distance_band(rows)])
    band = band_median.reindex(band_keys).to_numpy()
    use_lane = (lane["count"] >= MIN_LANE_LOADS).to_numpy()
    return pd.Series(np.where(use_lane, lane["median"].to_numpy(), band), index=rows.index)


def is_outlier(rows: pd.DataFrame, reference: pd.Series) -> pd.Series:
    ratio = rows["posted_rate"] / rows["distance"] / reference
    return ~ratio.between(OUTLIER_LOW, OUTLIER_HIGH)


def drop_target_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows priced above 2x or below 0.5x their typical rate per mile.

    Call on training rows only; the reference comes from the rows passed in.
    """
    outlier = is_outlier(df, reference_rpm(df, df))
    print(f"Dropped {int(outlier.sum())} target outliers from {len(df):,} training rows")
    return df[~outlier].copy()


def main_split(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (Jan-Aug training rows without outliers, Sep-Oct rows with outliers).

    Splitting before dropping outliers keeps the Sep-Oct error honest.
    """
    # Outliers are dropped from training only. Evaluation keeps them, because
    # bad prices still arrive in production and hiding them would flatter the score.
    train = drop_target_outliers(raw[raw["date"] <= TRAIN_END])
    val = raw[raw["date"] >= VAL_START].copy()
    return train, val


def fold_split(raw: pd.DataFrame, eval_start: str, eval_end: str):
    """Return (training rows before eval_start, eval rows) for one rolling fold.

    Outliers are dropped from the training months only; the eval month keeps them.
    """
    train = drop_target_outliers(raw[raw["date"] < eval_start])
    evaluation = raw[raw["date"].between(eval_start, eval_end)].copy()
    return train, evaluation
