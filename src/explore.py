"""Step 1 - Data exploration for the Freight Rate Prediction Challenge.

Run from the project root:  python src\\explore.py
Prints the facts that drive later decisions (time ranges, data-quality issues,
distribution shift). Nothing here changes the data.
"""
import numpy as np
import pandas as pd

TRAIN = "data/train_test.csv"
VALID = "data/validation.csv"
EARTH_RADIUS_MI = 3958.8


def haversine_miles(df):
    """Straight-line distance between pickup and delivery coordinates."""
    la1, lo1, la2, lo2 = [np.radians(df[c]) for c in
                          ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def main():
    t = pd.read_csv(TRAIN, parse_dates=["date"])
    v = pd.read_csv(VALID, parse_dates=["date"])
    t["lane"] = t.pickup + "->" + t.delivery
    v["lane"] = v.pickup + "->" + v.delivery
    t["rpm"] = t.posted_rate / t.distance  # rate per mile: comparable across distances

    print("== Shapes:", t.shape, v.shape)
    print("== Date ranges  train:", t.date.min().date(), "to", t.date.max().date(),
          "| validation:", v.date.min().date(), "to", v.date.max().date())
    print("== Missing values (train)\n", t.isna().sum()[t.isna().sum() > 0])
    print("== Missing values (validation)\n", v.isna().sum()[v.isna().sum() > 0])

    # Data-quality checks
    print("== Negative weights  train:", (t.weight < 0).sum(), " validation:", (v.weight < 0).sum())
    print("== Weight capped at 47,500 (abs):", (t.weight.abs() == 47500).sum())
    lane_med = t.groupby(["lane", "equipment"]).posted_rate.transform("median")
    ratio = t.posted_rate / lane_med
    print("== Rates >2x lane median:", (ratio > 2).sum(), " <0.5x lane median:", (ratio < 0.5).sum())
    dist_ratio = t.distance / haversine_miles(t)
    print("== Road distance / straight-line distance: median %.2f, rows >1.6: %d"
          % (dist_ratio.median(), (dist_ratio > 1.6).sum()))

    # Unseen categories in validation (cold-start problem)
    new_cities = set(v.pickup) | set(v.delivery)
    new_cities -= set(t.pickup) | set(t.delivery)
    print("== Cities only in validation:", sorted(new_cities))
    print("== Validation rows on lanes never seen in train:", (~v.lane.isin(t.lane)).sum())

    # Time patterns and market drift
    t["month"] = t.date.dt.month
    print("== Monthly medians (train)\n",
          t.groupby("month").agg(rpm=("rpm", "median"), market_index=("market_index", "mean")).round(3).T)
    v["month"] = v.date.dt.month
    print("== Validation market_index by month:", v.groupby("month").market_index.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
