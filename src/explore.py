"""Step 1 exploration: prints the facts that drove the later decisions.

Works on the raw files (before cleaning) and changes nothing.

Usage (from project root):
    python -m src.explore
"""

from src.data import haversine_miles, load_train, load_validation


def main() -> None:
    t = load_train()
    v = load_validation()
    for df in (t, v):
        df["lane"] = df["pickup"] + "->" + df["delivery"]
    t["rpm"] = t["posted_rate"] / t["distance"]

    print(f"Shapes: train {t.shape}, validation {v.shape}")
    print(
        f"Train dates {t['date'].min().date()} to {t['date'].max().date()}; "
        f"validation {v['date'].min().date()} to {v['date'].max().date()}"
    )
    print(f"Missing values (train):\n{t.isna().sum()[t.isna().sum() > 0].to_string()}")
    print(f"Missing values (validation):\n{v.isna().sum()[v.isna().sum() > 0].to_string()}")
    print(f"corr(distance, posted_rate): {t['distance'].corr(t['posted_rate']):.2f}")
    print(
        f"Median rate per mile by equipment:\n"
        f"{t.groupby('equipment')['rpm'].median().round(2).to_string()}"
    )

    print(
        f"Negative weights: train {(t['weight'] < 0).sum()}, validation {(v['weight'] < 0).sum()}"
    )
    print(f"Weight at the 47,500 cap: {(t['weight'].abs() == 47_500).sum()}")
    ratio = t["posted_rate"] / t.groupby(["lane", "equipment"])["posted_rate"].transform("median")
    print(f"Rates >2x lane median: {(ratio > 2).sum()}, <0.5x: {(ratio < 0.5).sum()}")
    dist_ratio = t["distance"] / haversine_miles(t)
    print(
        f"Road / straight-line distance: median {dist_ratio.median():.2f}, "
        f"rows above 1.6: {(dist_ratio > 1.6).sum()}"
    )

    train_cities = set(t["pickup"]) | set(t["delivery"])
    new_cities = sorted((set(v["pickup"]) | set(v["delivery"])) - train_cities)
    touches_new = v["pickup"].isin(new_cities) | v["delivery"].isin(new_cities)
    print(f"Cities only in validation: {new_cities}")
    print(f"Validation rows touching a new city: {touches_new.sum()} ({touches_new.mean():.1%})")
    print(f"Validation rows on lanes never seen in train: {(~v['lane'].isin(t['lane'])).sum()}")

    monthly = t.groupby(t["date"].dt.month).agg(
        rpm=("rpm", "median"), market_index=("market_index", "mean")
    )
    print(f"Monthly median RPM and mean market_index (train):\n{monthly.round(3).T.to_string()}")
    print(
        "Validation market_index by month: "
        f"{v.groupby(v['date'].dt.month)['market_index'].mean().round(3).to_dict()}"
    )


if __name__ == "__main__":
    main()
