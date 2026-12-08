"""LightGBM training and model selection.

Scores the baseline and a few LightGBM variants on the main split (train
Jan-Aug, validate Sep-Oct) and on four rolling monthly folds. Writes both
tables to reports/results/; predict.py reads the fold table to choose the
number of trees for the final model.

Usage (from project root):
    python -m src.train
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baseline import baseline_reference, evaluate, format_metrics
from src.config import (
    FOLDS,
    LGBM_EARLY_STOP_START,
    LGBM_TRAIN_END,
    RECENCY_HALF_LIFE_DAYS,
    RESULTS_DIR,
    ROLLING_FOLDS_FILE,
    SEED,
)
from src.data import clean, fold_split, load_train, main_split
from src.features import build_features, compute_target_encodings

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "mae",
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
MAX_ROUNDS = 2000
EARLY_STOP_PATIENCE = 50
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
    grad: pd.DataFrame,
    es: pd.DataFrame | None = None,
    with_qs: bool = False,
    target: str = "rpm",
    weighted: bool = True,
    params: dict | None = None,
    num_rounds: int = MAX_ROUNDS,
) -> dict:
    """Fit target encodings and LightGBM on grad rows.

    With es rows, stop early when MAE on es stops improving. Without them,
    train exactly num_rounds trees (used for the final model).
    """
    encodings = compute_target_encodings(grad)
    train_set = lgb.Dataset(
        build_features(grad, encodings, with_qs),
        get_target(grad, target),
        weight=recency_weights(grad["date"]) if weighted else None,
    )
    if es is None:
        model = lgb.train(params or LGBM_PARAMS, train_set, num_boost_round=num_rounds)
    else:
        es_set = lgb.Dataset(
            build_features(es, encodings, with_qs), get_target(es, target), reference=train_set
        )
        model = lgb.train(
            params or LGBM_PARAMS,
            train_set,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[es_set],
            callbacks=[lgb.early_stopping(EARLY_STOP_PATIENCE, verbose=False)],
        )
    return {
        "model": model,
        "encodings": encodings,
        "with_qs": with_qs,
        "target": target,
        "level": 1.0,
    }


def with_level_fix(fit: dict, recent: pd.DataFrame, history: pd.DataFrame) -> dict:
    """Scale predictions by the median actual/predicted ratio on recent loads.

    Prices drifted upward through 2025 and no feature can extrapolate a trend,
    so the model runs a few percent low on the month after its training data.
    Like a pricing desk checking last month's quotes against what loads paid,
    this measures that gap on a month the model never trained on. history
    (the rows before recent) is the reference for skipping outlier rows.
    """
    _, _, outlier = baseline_reference(history, recent)
    ratio = recent["posted_rate"] / predict_lgbm(fit, recent)
    return {**fit, "level": float(ratio[~outlier].median())}


def fit_with_level_fix(grad: pd.DataFrame, es: pd.DataFrame, **options) -> dict:
    """fit_lgbm on grad rows, then measure the level correction on the es month."""
    return with_level_fix(fit_lgbm(grad, es, **options), es, grad)


def predict_lgbm(fit: dict, df: pd.DataFrame) -> pd.Series:
    """Predicted rate in dollars for cleaned rows."""
    X = build_features(df, fit["encodings"], fit["with_qs"])
    raw = pd.Series(fit["model"].predict(X), index=df.index)
    if fit["target"] == "rpm":
        return raw.clip(lower=MIN_RPM) * df["distance"] * fit["level"]
    return np.exp(raw) * fit["level"]


def score_split(grad, es, evaluation, variants) -> list[dict]:
    """Score the baseline and each LightGBM variant on one evaluation window.

    The baseline and the outlier flags use every training row before the
    window; LightGBM encodings use gradient rows only so early stopping is
    judged on rows the encodings have not seen.
    """
    actual = evaluation["posted_rate"]
    base, seen, outlier = baseline_reference(pd.concat([grad, es]), evaluation)
    rows = [
        {
            "model": "Baseline",
            **evaluate(actual, base, outlier, seen),
            "best_iteration": 0,
            "level": 1.0,
        }
    ]
    for name in variants:
        options = dict(VARIANTS[name])
        if options.pop("level_fix", True):
            fit = fit_with_level_fix(grad, es, **options)
        else:
            fit = fit_lgbm(grad, es, **options)
        rows.append(
            {
                "model": name,
                **evaluate(actual, predict_lgbm(fit, evaluation), outlier, seen),
                "best_iteration": fit["model"].best_iteration,
                "level": fit["level"],
            }
        )
    return rows


def main_split_parts(raw: pd.DataFrame):
    """Return (gradient Jan-Jul, early-stop Aug, validation Sep-Oct) rows."""
    train, val = main_split(raw)
    grad = train[train["date"] <= LGBM_TRAIN_END]
    es = train[train["date"] >= LGBM_EARLY_STOP_START]
    return grad, es, val


def run_main_split(raw: pd.DataFrame) -> pd.DataFrame:
    grad, es, val = main_split_parts(raw)
    table = pd.DataFrame(score_split(grad, es, val, VARIANTS))
    print("\nMain split: train Jan-Aug, validate Sep-Oct")
    for row in table.to_dict("records"):
        print(format_metrics(row["model"], row))
    return table


def run_rolling_folds(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, grad_end, es_start, eval_start, eval_end in FOLDS:
        grad, es, evaluation = fold_split(raw, grad_end, es_start, eval_start, eval_end)
        for row in score_split(grad, es, evaluation, FOLD_VARIANTS):
            rows.append({"fold": label, **row})
    table = pd.DataFrame(rows)

    print("\nRolling folds, clean MAE ($):")
    pivot = table.pivot(index="model", columns="fold", values="MAE_clean")[[f[0] for f in FOLDS]]
    print(pivot.assign(Avg=pivot.mean(axis=1)).round(0).to_string())
    print("\nRolling folds, MAE on all rows ($):")
    pivot = table.pivot(index="model", columns="fold", values="MAE")[[f[0] for f in FOLDS]]
    print(pivot.assign(Avg=pivot.mean(axis=1)).round(0).to_string())
    final = table[table["model"] == FINAL_MODEL]
    print(f"\nFinal model best iterations: {final['best_iteration'].tolist()}")
    print(f"Final model level corrections: {final['level'].round(3).tolist()}")
    return table


def print_feature_importance(raw: pd.DataFrame) -> None:
    grad, es, _ = main_split_parts(raw)
    model = fit_lgbm(grad, es)["model"]
    gain = pd.Series(model.feature_importance("gain"), index=model.feature_name())
    share = (gain / gain.sum() * 100).sort_values(ascending=False)
    print("\nFeature importance, final model on main split (% of gain):")
    print(share.round(1).to_string())


def main() -> None:
    raw = clean(load_train())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_main_split(raw).to_csv(RESULTS_DIR / "main_split.csv", index=False)
    run_rolling_folds(raw).to_csv(ROLLING_FOLDS_FILE, index=False)
    print_feature_importance(raw)


if __name__ == "__main__":
    main()
