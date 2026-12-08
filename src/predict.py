"""Fit the final model on all Jan-Oct data and write both deliverable files.

- validation_predictions.csv: template order and columns, predicted_rate filled.
- december-chart-inputs.csv: predicted_rate filled in place, other columns untouched.

The tree count is the average best iteration from the rolling folds, so no
early stopping ever looks at the period being predicted. Run src.train first.

Usage (from project root):
    python -m src.predict
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import BLUE, MUTED, ORANGE, TEXT, style_axis
from src.config import (
    DECEMBER_FILE,
    FIGURES_DIR,
    PREDICTIONS_OUT,
    ROLLING_FOLDS_FILE,
    TEMPLATE_FILE,
)
from src.data import clean, drop_target_outliers, load_december, load_train, load_validation
from src.train import FINAL_MODEL, fit_lgbm, predict_lgbm, with_level_fix

matplotlib.use("Agg")

CHART_LANE = ("Lexington->Fort Wayne", "Dry Van")
LAST_MONTH_START = "2025-10-01"


def fit_final_model(train_raw: pd.DataFrame, trees: int) -> dict:
    """Fit on all Jan-Oct rows; measure the level correction on October.

    The correction comes from a model trained on Jan-Sep predicting October,
    the same "train on the past, check on the latest month" step the rolling
    folds used.
    """
    october = train_raw["date"] >= LAST_MONTH_START
    history = drop_target_outliers(train_raw[~october])
    checker = with_level_fix(fit_lgbm(history, num_rounds=trees), train_raw[october], history)
    print(f"Level correction measured on October: {checker['level']:.4f}")
    fit = fit_lgbm(drop_target_outliers(train_raw), num_rounds=trees)
    return {**fit, "level": checker["level"]}


def final_tree_count() -> int:
    folds = pd.read_csv(ROLLING_FOLDS_FILE)
    return round(folds.loc[folds["model"] == FINAL_MODEL, "best_iteration"].mean())


def check_positive_finite(pred: pd.Series, label: str) -> None:
    if pred.isna().any() or not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError(f"{label}: predictions must be positive and finite")


def write_validation_predictions(fit: dict, val: pd.DataFrame) -> pd.Series:
    """Fill the template by load_id, keeping its row and column order."""
    pred = pd.Series(predict_lgbm(fit, val).to_numpy(), index=val["load_id"])
    template = pd.read_csv(TEMPLATE_FILE)
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    check_positive_finite(template["predicted_rate"], "validation")
    template.to_csv(PREDICTIONS_OUT, index=False)
    print(f"Wrote {len(template):,} predictions to {PREDICTIONS_OUT.name}")
    return pred


def city_coordinates(train: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city; every city has a single fixed coordinate in the data."""
    cols = ["city", "lat", "lon"]
    pickups = train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(cols, axis=1)
    deliveries = train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(cols, axis=1)
    return pd.concat([pickups, deliveries]).drop_duplicates("city").set_index("city")


def december_features(train_raw: pd.DataFrame, val_raw: pd.DataFrame) -> pd.DataFrame:
    """Give the December rows the inputs the model needs, then clean them like training.

    The file has no coordinates or market_index. Coordinates come from the city
    table; market_index is each date's mean over the Nov-Dec loads, which is
    the best available reading of the market on that day.
    """
    dec = load_december()
    coords = city_coordinates(train_raw)
    for end in ("pickup", "delivery"):
        dec[f"{end}_lat"] = dec[end].map(coords["lat"])
        dec[f"{end}_lon"] = dec[end].map(coords["lon"])
    dec["market_index"] = dec["date"].map(val_raw.groupby("date")["market_index"].mean())
    return clean(dec)


def write_december(fit: dict, train_raw: pd.DataFrame, val_raw: pd.DataFrame) -> pd.DataFrame:
    """Fill predicted_rate in the December file in place, other columns untouched."""
    dec = december_features(train_raw, val_raw)
    pred = predict_lgbm(fit, dec).round(2)
    check_positive_finite(pred, "december")
    # re-read as plain text so dates and numbers are written back exactly as given
    original = pd.read_csv(DECEMBER_FILE, dtype=str)
    original["predicted_rate"] = pred.to_numpy()
    original.to_csv(DECEMBER_FILE, index=False)
    print(f"Filled 31 December predictions in {DECEMBER_FILE.name}")
    return dec.assign(predicted_rate=pred.to_numpy())


def lane_history(train: pd.DataFrame) -> pd.DataFrame:
    lane, equipment = CHART_LANE
    return train[(train["lane"] == lane) & (train["equipment"] == equipment)]


def sanity_check_validation(pred: pd.Series, train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Compare predicted rates with training rates, overall and for new-city loads."""
    pred = pd.Series(pred.to_numpy(), index=val.index)
    known = set(train["pickup"]) | set(train["delivery"])
    new_city = ~(val["pickup"].isin(known) & val["delivery"].isin(known))
    rpm_pred = pred / val["distance"]
    rpm_train = train["posted_rate"] / train["distance"]
    quantiles = [0.01, 0.25, 0.5, 0.75, 0.99]
    summary = pd.DataFrame(
        {
            "train rate": train["posted_rate"].quantile(quantiles),
            "predicted rate": pred.quantile(quantiles),
            "train $/mile": rpm_train.quantile(quantiles),
            "predicted $/mile": rpm_pred.quantile(quantiles),
        }
    )
    print("\nValidation predictions vs training (quantiles):")
    print(summary.round(2).to_string())
    print(f"Min prediction ${pred.min():,.2f}, max ${pred.max():,.2f}")
    print(
        f"Median $/mile by equipment, train: "
        f"{rpm_train.groupby(train['equipment']).median().round(2).to_dict()}"
    )
    print(
        f"Median $/mile by equipment, predicted: "
        f"{rpm_pred.groupby(val['equipment']).median().round(2).to_dict()}"
    )
    print(
        f"New-city loads: {int(new_city.sum()):,}; median predicted $/mile "
        f"{rpm_pred[new_city].median():.2f} vs {rpm_pred[~new_city].median():.2f} for the rest"
    )

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(1.0, 3.5, 60)
    ax.hist(
        rpm_train.clip(1.0, 3.5),
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color=ORANGE,
        label="Actual, Jan-Oct training",
    )
    ax.hist(
        rpm_pred.clip(1.0, 3.5),
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color=BLUE,
        label="Predicted, Nov-Dec",
    )
    ax.set_xlabel("Rate per mile ($), clipped to 1.0-3.5", color=TEXT)
    ax.set_ylabel("Share of loads (density)", color=TEXT)
    ax.set_title(
        "Nov-Dec predictions sit inside the training range", loc="left", fontsize=11, color=TEXT
    )
    ax.legend(frameon=False, fontsize=8.5)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predictions_vs_training.png", dpi=160)
    plt.close(fig)


def sanity_check_december(dec: pd.DataFrame, train: pd.DataFrame) -> None:
    """Compare the December curve with this lane's own history."""
    history = lane_history(train)
    monthly = history.groupby(history["date"].dt.month)["posted_rate"].agg(["count", "mean"])
    print(f"\n{CHART_LANE[0]} {CHART_LANE[1]} history, mean rate by month:")
    print(monthly.round(0).T.to_string())
    by_day = dec.groupby(dec["date"].dt.day_name())["predicted_rate"].mean()
    print(
        f"December: min ${dec['predicted_rate'].min():,.0f}, "
        f"max ${dec['predicted_rate'].max():,.0f}, mean ${dec['predicted_rate'].mean():,.0f}"
    )
    print(f"December mean by weekday: {by_day.round(0).to_dict()}")
    print(
        f"corr(December market_index, prediction): "
        f"{dec['market_index'].corr(dec['predicted_rate']):.2f}"
    )

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.scatter(
        history["date"],
        history["posted_rate"],
        s=28,
        color=ORANGE,
        label="Actual loads, Jan-Oct (~360 mi)",
        zorder=3,
    )
    ax.plot(
        dec["date"],
        dec["predicted_rate"],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=4,
        label="December prediction (360 mi, 32,000 lb)",
    )
    ax.set_ylabel("Rate ($)", color=TEXT)
    ax.set_title(
        "Lexington to Fort Wayne, Dry Van: December vs history", loc="left", fontsize=11, color=TEXT
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.tick_params(axis="x", labelcolor=MUTED)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "december_vs_history.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_raw = clean(load_train())
    val_raw = load_validation()
    val = clean(val_raw)
    train = drop_target_outliers(train_raw)

    trees = final_tree_count()
    print(f"Fitting final model on {len(train):,} Jan-Oct rows with {trees} trees")
    fit = fit_final_model(train_raw, trees)

    pred = write_validation_predictions(fit, val)
    dec = write_december(fit, train_raw, val_raw)
    sanity_check_validation(pred, train, val)
    sanity_check_december(dec, train)
    print(f"Sanity charts saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
