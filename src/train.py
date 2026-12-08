"""LightGBM training, tree-count selection and model comparison.

Input: cleaned Jan-Oct loads. Output: tree_count, main_split and rolling_folds tables.
Every fold trains only on earlier months, with a fixed tree count and no early stopping.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baseline import baseline_reference, evaluate, format_metrics
from src.config import (
    FOLDS,
    RECENCY_HALF_LIFE_DAYS,
    RESULTS_DIR,
    ROLLING_FOLDS_FILE,
    SEED,
    TREE_COUNT_FILE,
    TREE_GRID,
    VAL_START,
)
from src.data import clean, fold_split, load_train, main_split
from src.features import build_features, compute_target_encodings

LGBM_PARAMS = {
    "objective": "regression",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "verbose": -1,
    "seed": SEED,
}
MIN_RPM = 0.10  # floor so a prediction can never be zero or negative

FINAL_MODEL = "LGBM final"

# Each variant changes one thing from the final model, which is recency-weighted,
# rate-per-mile target, no quote_signal, with the last-month level correction.
VARIANTS = {
    "LGBM + quote_signal": {"with_qs": True},
    "LGBM unweighted": {"weighted": False},
    "LGBM log-rate target": {"target": "log_rate"},
    "LGBM no level fix": {"level_fix": False},
    FINAL_MODEL: {},
}
FOLD_VARIANTS = ["LGBM + quote_signal", "LGBM unweighted", "LGBM no level fix", FINAL_MODEL]


def get_target(df: pd.DataFrame, target: str) -> pd.Series:
    if target == "rpm":
        return df["posted_rate"] / df["distance"]
    return np.log(df["posted_rate"])


def recency_weights(dates: pd.Series) -> pd.Series:
    """Halve a row's weight for every RECENCY_HALF_LIFE_DAYS before the newest row."""
    age_days = (dates.max() - dates).dt.days
    return 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)


def fit_lgbm(
    train: pd.DataFrame,
    trees: int,
    with_qs: bool = False,
    target: str = "rpm",
    weighted: bool = True,
    params: dict | None = None,
) -> dict:
    """Fit target encodings and exactly `trees` LightGBM trees on train rows."""
    # Encodings are fit on this model's training rows only; evaluation rows just
    # look them up, so no price from the evaluated period leaks into the features.
    encodings = compute_target_encodings(train)
    train_set = lgb.Dataset(
        build_features(train, encodings, with_qs),
        get_target(train, target),
        weight=recency_weights(train["date"]) if weighted else None,
    )
    return {
        "model": lgb.train(params or LGBM_PARAMS, train_set, num_boost_round=trees),
        "encodings": encodings,
        "with_qs": with_qs,
        "target": target,
        "trees": trees,
        "level": 1.0,
    }


def predict_lgbm(fit: dict, df: pd.DataFrame) -> pd.Series:
    """Predicted rate in dollars for cleaned rows, using the first fit["trees"] trees."""
    X = build_features(df, fit["encodings"], fit["with_qs"])
    raw = pd.Series(fit["model"].predict(X, num_iteration=fit["trees"]), index=df.index)
    if fit["target"] == "rpm":
        return raw.clip(lower=MIN_RPM) * df["distance"] * fit["level"]
    return np.exp(raw) * fit["level"]


def level_factor(checker: dict, recent: pd.DataFrame, history: pd.DataFrame) -> float:
    """Median actual/predicted ratio on recent loads the checker never trained on.

    Prices drifted upward through 2025 and no feature can extrapolate a trend,
    so the model runs a few percent low on the month after its training data.
    Like a pricing desk checking last month's quotes against what loads paid,
    this measures that gap. history (the checker's training rows) is the
    reference for skipping outlier rows.
    """
    _, _, outlier = baseline_reference(history, recent)
    ratio = recent["posted_rate"] / predict_lgbm(checker, recent)
    return float(ratio[~outlier].median())


def split_last_month(train: pd.DataFrame, eval_start: str):
    """Split training rows into (before the last month, the last month).

    The last month is the calendar month just before eval_start.
    """
    month_start = pd.Timestamp(eval_start) - pd.DateOffset(months=1)
    return train[train["date"] < month_start], train[train["date"] >= month_start]


def fit_with_level_fix(train: pd.DataFrame, eval_start: str, trees: int, **options) -> dict:
    """Fit on all train rows and attach the last-month level correction.

    The correction comes from a second "checker" model trained only on the
    months before the last training month, predicting that month. So the month
    it is measured on is always before the evaluated period and never seen by
    the model that measures it.
    """
    before, last_month = split_last_month(train, eval_start)
    checker = fit_lgbm(before, trees, **options)
    level = level_factor(checker, last_month, before)
    return {**fit_lgbm(train, trees, **options), "level": level}


def score_split(train, evaluation, eval_start, variants, trees) -> list[dict]:
    """Score the baseline and each LightGBM variant on one evaluation window."""
    actual = evaluation["posted_rate"]
    base, seen, outlier = baseline_reference(train, evaluation)
    rows = [{"model": "Baseline", **evaluate(actual, base, outlier, seen), "level": 1.0}]
    for name in variants:
        options = dict(VARIANTS[name])
        if options.pop("level_fix", True):
            fit = fit_with_level_fix(train, eval_start, trees, **options)
        else:
            fit = fit_lgbm(train, trees, **options)
        pred = predict_lgbm(fit, evaluation)
        rows.append({"model": name, **evaluate(actual, pred, outlier, seen), "level": fit["level"]})
    return rows


def choose_tree_count(raw: pd.DataFrame) -> int:
    """Pick the tree count with the best average clean MAE over the rolling folds.

    Each model is fit once with the largest count; smaller counts reuse its
    first trees, which is exactly what training that many trees would give.
    """
    rows = []
    for label, eval_start, eval_end in FOLDS:
        train, evaluation = fold_split(raw, eval_start, eval_end)
        before, last_month = split_last_month(train, eval_start)
        checker = fit_lgbm(before, max(TREE_GRID))
        full = fit_lgbm(train, max(TREE_GRID))
        _, seen, outlier = baseline_reference(train, evaluation)
        for trees in TREE_GRID:
            level = level_factor({**checker, "trees": trees}, last_month, before)
            pred = predict_lgbm({**full, "trees": trees, "level": level}, evaluation)
            m = evaluate(evaluation["posted_rate"], pred, outlier, seen)
            rows.append({"fold": label, "trees": trees, "MAE_clean": m["MAE_clean"]})
    table = pd.DataFrame(rows).pivot(index="trees", columns="fold", values="MAE_clean")
    table = table[[f[0] for f in FOLDS]]
    table["Avg"] = table.mean(axis=1)
    # whole-dollar ties go to the smaller (faster, less overfit) model
    chosen = int(table["Avg"].round(0).idxmin())
    table["chosen"] = table.index == chosen
    print("Tree count search, clean MAE ($) on the rolling folds:")
    print(table.round(1).to_string())
    print(f"Chosen tree count: {chosen}")
    table.to_csv(TREE_COUNT_FILE)
    return chosen


def chosen_tree_count() -> int:
    table = pd.read_csv(TREE_COUNT_FILE)
    return int(table.loc[table["chosen"], "trees"].iloc[0])


def run_main_split(raw: pd.DataFrame, trees: int) -> pd.DataFrame:
    train, val = main_split(raw)
    table = pd.DataFrame(score_split(train, val, VAL_START, VARIANTS, trees))
    print("\nMain split: train Jan-Aug, validate Sep-Oct")
    for row in table.to_dict("records"):
        print(format_metrics(row["model"], row))
    return table


def run_rolling_folds(raw: pd.DataFrame, trees: int) -> pd.DataFrame:
    rows = []
    # Each fold trains only on months before the one it is scored on, the same
    # way the final model predicts Nov-Dec from Jan-Oct. A random split would
    # let the model see the future.
    for label, eval_start, eval_end in FOLDS:
        train, evaluation = fold_split(raw, eval_start, eval_end)
        for row in score_split(train, evaluation, eval_start, FOLD_VARIANTS, trees):
            rows.append({"fold": label, **row})
    table = pd.DataFrame(rows)
    order = [f[0] for f in FOLDS]
    for metric, title in [("MAE_clean", "clean MAE"), ("MAE", "MAE on all rows")]:
        pivot = table.pivot(index="model", columns="fold", values=metric)[order]
        print(f"\nRolling folds, {title} ($):")
        print(pivot.assign(Avg=pivot.mean(axis=1)).round(0).to_string())
    final = table[table["model"] == FINAL_MODEL]
    print(f"\nFinal model level corrections: {final['level'].round(3).tolist()}")
    return table


def print_feature_importance(raw: pd.DataFrame, trees: int) -> None:
    train, _ = main_split(raw)
    model = fit_lgbm(train, trees)["model"]
    gain = pd.Series(model.feature_importance("gain"), index=model.feature_name())
    share = (gain / gain.sum() * 100).sort_values(ascending=False)
    print("\nFeature importance, final model on main split (% of gain):")
    print(share.round(1).to_string())


def main() -> None:
    raw = clean(load_train())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    trees = choose_tree_count(raw)
    run_main_split(raw, trees).to_csv(RESULTS_DIR / "main_split.csv", index=False)
    run_rolling_folds(raw, trees).to_csv(ROLLING_FOLDS_FILE, index=False)
    print_feature_importance(raw, trees)


if __name__ == "__main__":
    main()
