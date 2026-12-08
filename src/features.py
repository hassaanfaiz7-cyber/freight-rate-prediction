"""Feature engineering for the freight rate model.

Two rules keep this leakage-free:
  1. compute_target_encodings() only ever receives training rows.
  2. build_features() only looks encodings up; it never fits anything.

month and day-of-year are deliberately absent: Nov-Dec never appear in
training, so a tree has nothing to learn for those values. market_index is
observed every day and carries the time signal instead.
"""

import numpy as np
import pandas as pd

from src.config import SMOOTHING_ALPHA
from src.data import haversine_miles

# Fixed order so the integer codes never change between runs
EQUIPMENT_ORDER = ["Dry Van", "Flatbed", "Reefer"]

FEATURE_COLS = [
    "distance",
    "log_distance",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "straight_line_dist",
    "dist_ratio",
    "dist_anomaly",
    "equipment_code",
    "day_of_week",
    "market_index",
    "lane_rpm_enc",
    "pickup_rpm_enc",
    "delivery_rpm_enc",
]


def smoothed_means(rpm: pd.Series, keys, fallback) -> dict:
    """Shrink each group's mean RPM toward a fallback by its load count.

    fallback is either a constant or a function of the group key.
    """
    stats = rpm.groupby(keys).agg(["mean", "count"])
    result = {}
    for key, (mean, count) in stats.iterrows():
        prior = fallback(key) if callable(fallback) else fallback
        result[key] = (count * mean + SMOOTHING_ALPHA * prior) / (count + SMOOTHING_ALPHA)
    return result


def compute_target_encodings(train: pd.DataFrame) -> dict:
    """Smoothed rate-per-mile lookups built from training rows only.

    Lanes shrink toward their equipment mean (equipment is the main price
    driver); cities shrink toward the global mean.
    """
    rpm = train["posted_rate"] / train["distance"]
    global_rpm = float(rpm.mean())
    equip_rpm = rpm.groupby(train["equipment"]).mean().to_dict()
    return {
        "lane_rpm": smoothed_means(
            rpm, [train["lane"], train["equipment"]], lambda key: equip_rpm[key[1]]
        ),
        "pickup_rpm": smoothed_means(rpm, train["pickup"], global_rpm),
        "delivery_rpm": smoothed_means(rpm, train["delivery"], global_rpm),
        "equip_rpm": equip_rpm,
        "global_rpm": global_rpm,
    }


def build_features(
    df: pd.DataFrame, encodings: dict, with_quote_signal: bool = False
) -> pd.DataFrame:
    """Assemble the model's feature matrix from cleaned rows and fitted encodings.

    Unseen lanes fall back to the equipment mean, unseen cities to the global mean.
    """
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["straight_line_dist"] = haversine_miles(df)
    # clip avoids dividing by ~0 if pickup and delivery share coordinates
    df["dist_ratio"] = df["distance"] / df["straight_line_dist"].clip(lower=1.0)
    df["dist_anomaly"] = df["dist_anomaly"].astype(int)
    df["equipment_code"] = pd.Categorical(df["equipment"], categories=EQUIPMENT_ORDER).codes
    df["day_of_week"] = df["date"].dt.dayofweek

    equip_rpm = encodings["equip_rpm"]
    global_rpm = encodings["global_rpm"]
    df["lane_rpm_enc"] = [
        encodings["lane_rpm"].get((lane, equip), equip_rpm.get(equip, global_rpm))
        for lane, equip in zip(df["lane"], df["equipment"], strict=True)
    ]
    df["pickup_rpm_enc"] = df["pickup"].map(encodings["pickup_rpm"]).fillna(global_rpm)
    df["delivery_rpm_enc"] = df["delivery"].map(encodings["delivery_rpm"]).fillna(global_rpm)

    cols = FEATURE_COLS + (["quote_signal"] if with_quote_signal else [])
    return df[cols]
