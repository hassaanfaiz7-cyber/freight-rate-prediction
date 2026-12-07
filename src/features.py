"""Feature engineering for the freight rate model.

Two rules that keep this leakage-free:
  1. compute_target_encodings() must receive ONLY training rows.
  2. build_features() looks up pre-computed encodings; it never fits anything.

Leakage audit (is each feature known when quoting a load?):
  distance          YES — fixed input provided at quote time
  log_distance      YES — derived from distance
  weight            YES — shipper declares weight before quote
  pickup/del lat/lon YES — city is known at quote time
  straight_line_dist YES — derived from lat/lon
  dist_ratio         YES — derived from known inputs
  dist_anomaly       YES — derived from known inputs
  equipment_code     YES — shipper specifies equipment type
  day_of_week        YES — quote date is known
  market_index       YES — real-time market signal included in every row
  quote_signal       YES — market signal included in every row
  lane_rpm_enc       YES — computed from PAST loads only via target encoding
  pickup_rpm_enc     YES — same
  delivery_rpm_enc   YES — same

month / day_of_year are deliberately excluded: Nov-Dec never appear in training,
so trees would have no basis to interpolate seasonal effects for those values.
market_index is the time signal — it was observed across all training months and
moves with market conditions, so the model learns: high market_index → higher rate.
"""

import numpy as np
import pandas as pd

from src.config import SMOOTHING_ALPHA

EARTH_RADIUS_MI = 3958.8
EQUIPMENT_ORDER = ["Dry Van", "Flatbed", "Reefer"]  # fixed order for consistent label encoding

# Ordered list of features build_features() produces (without quote_signal).
# Append "quote_signal" when with_quote_signal=True.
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


def haversine_miles(df: pd.DataFrame) -> pd.Series:
    """Straight-line distance from pickup to delivery coordinates in miles."""
    la1, lo1, la2, lo2 = [
        np.radians(df[c])
        for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    ]
    a = (
        np.sin((la2 - la1) / 2) ** 2
        + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def compute_target_encodings(train: pd.DataFrame) -> dict:
    """Return smoothed rate-per-mile lookup tables built from training rows only.

    Smoothing formula:  smoothed = (k * group_mean + alpha * fallback) / (k + alpha)

    Lane+equipment encoding: fallback = equipment mean RPM.
    City encodings: fallback = global mean RPM (city effect is location-specific,
    not equipment-specific, so we smooth toward the overall average).

    IMPORTANT: call this only on training rows. Never pass validation rows.
    """
    train = train.copy()
    train["rpm"] = train["posted_rate"] / train["distance"]

    global_mean = float(train["rpm"].mean())
    equip_mean = train.groupby("equipment")["rpm"].mean().to_dict()

    # Lane + equipment encoding (fallback = equipment mean)
    le = train.groupby(["lane", "equipment"])["rpm"]
    le_counts = le.count()
    le_means = le.mean()
    lane_rpm: dict = {}
    for lane, equip in le_counts.index:
        fb = equip_mean.get(equip, global_mean)
        k = int(le_counts[(lane, equip)])
        lane_rpm[(lane, equip)] = (k * le_means[(lane, equip)] + SMOOTHING_ALPHA * fb) / (
            k + SMOOTHING_ALPHA
        )

    # Pickup city encoding (fallback = global mean)
    pu = train.groupby("pickup")["rpm"]
    pu_counts = pu.count()
    pu_means = pu.mean()
    pickup_rpm: dict = {}
    for city in pu_counts.index:
        k = int(pu_counts[city])
        pickup_rpm[city] = (k * pu_means[city] + SMOOTHING_ALPHA * global_mean) / (
            k + SMOOTHING_ALPHA
        )

    # Delivery city encoding (fallback = global mean)
    de = train.groupby("delivery")["rpm"]
    de_counts = de.count()
    de_means = de.mean()
    delivery_rpm: dict = {}
    for city in de_counts.index:
        k = int(de_counts[city])
        delivery_rpm[city] = (k * de_means[city] + SMOOTHING_ALPHA * global_mean) / (
            k + SMOOTHING_ALPHA
        )

    return {
        "lane_rpm": lane_rpm,
        "pickup_rpm": pickup_rpm,
        "delivery_rpm": delivery_rpm,
        "equip_rpm": equip_mean,
        "global_rpm": global_mean,
    }


def build_features(
    df: pd.DataFrame,
    encodings: dict,
    with_quote_signal: bool = True,
) -> pd.DataFrame:
    """Assemble the feature matrix for one dataset split.

    Looks up pre-computed encodings; never fits anything. Safe to call on
    training or validation rows.
    """
    df = df.copy()

    # Distance features
    df["log_distance"] = np.log(df["distance"])

    has_latlon = all(
        c in df.columns
        for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    )
    if has_latlon:
        sl = haversine_miles(df)
        df["straight_line_dist"] = sl
        # clip to 1.0 to avoid division by zero for loads at same coordinates
        df["dist_ratio"] = df["distance"] / sl.clip(lower=1.0)
    else:
        df["straight_line_dist"] = df["distance"]
        df["dist_ratio"] = 1.0

    # dist_anomaly was added by apply_base_cleaning; default False if absent
    df["dist_anomaly"] = df.get("dist_anomaly", pd.Series(False, index=df.index)).astype(int)

    # Equipment as an integer code (Dry Van=0, Flatbed=1, Reefer=2)
    df["equipment_code"] = pd.Categorical(df["equipment"], categories=EQUIPMENT_ORDER).codes

    # Day of week only — not month or day-of-year (Nov-Dec are outside training range,
    # so the tree has no training signal for those values; market_index carries the time effect)
    df["day_of_week"] = df["date"].dt.dayofweek

    # Target encodings: look up pre-computed values, never re-fit here
    enc_lane = encodings["lane_rpm"]
    enc_pickup = encodings["pickup_rpm"]
    enc_delivery = encodings["delivery_rpm"]
    eq_rpm = encodings["equip_rpm"]
    g_rpm = encodings["global_rpm"]

    df["lane_rpm_enc"] = [
        enc_lane.get((lane, eq), eq_rpm.get(eq, g_rpm))
        for lane, eq in zip(df["lane"], df["equipment"])
    ]
    df["pickup_rpm_enc"] = df["pickup"].map(enc_pickup).fillna(g_rpm)
    df["delivery_rpm_enc"] = df["delivery"].map(enc_delivery).fillna(g_rpm)

    cols = list(FEATURE_COLS)
    if with_quote_signal:
        cols.append("quote_signal")

    return df[cols].copy()
