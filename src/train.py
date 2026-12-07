"""LightGBM training and evaluation for freight rate prediction.

Runs four experiments: {rpm, log_rate} × {with/without quote_signal}.
Target selection (a) rpm vs (b) log_rate is empirical: train both and keep the winner.
quote_signal is kept only if it improves the winning target's MAE.

Usage (from project root):
    python -m src.train
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baseline import (
    build_rpm_lookups,
    compute_metrics,
    flag_val_outliers,
    predict_baseline,
    print_metrics,
)
from src.config import (
    LGBM_EARLY_STOP_START,
    LGBM_TRAIN_END,
    SEED,
    TRAIN_END,
    VAL_START,
)
from src.data import apply_base_cleaning, drop_target_outliers, load_train
from src.features import build_features, compute_target_encodings

# ── hyperparameters ───────────────────────────────────────────────────────────

LGBM_PARAMS = {
    "objective": "regression",  # L2 (RMSE) loss: stable and well-tested
    "metric": "mae",            # monitor MAE during early stopping
    "num_leaves": 63,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,   # column subsampling per tree
    "bagging_fraction": 0.8,   # row subsampling per tree
    "bagging_freq": 1,
    "min_child_samples": 20,   # prevents fitting to tiny leaves
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "verbose": -1,
    "seed": SEED,
}
MAX_ROUNDS = 2000
EARLY_STOP_PATIENCE = 50

# ── target helpers ────────────────────────────────────────────────────────────


def get_target(df: pd.DataFrame, target: str) -> pd.Series:
    """Extract the training target series from a dataframe."""
    if target == "rpm":
        return df["posted_rate"] / df["distance"]
    if target == "log_rate":
        return np.log(df["posted_rate"])
    raise ValueError(f"Unknown target: {target}")


def predict_rate(
    model: lgb.Booster, X: pd.DataFrame, distance: pd.Series, target: str
) -> pd.Series:
    """Convert raw model output back to dollars."""
    raw = pd.Series(model.predict(X), index=X.index)
    if target == "rpm":
        # clip at $0.10/mile to avoid negative predictions on extreme inputs
        return (raw.clip(lower=0.10) * distance).rename("predicted_rate")
    if target == "log_rate":
        return np.exp(raw).rename("predicted_rate")
    raise ValueError(f"Unknown target: {target}")


# ── training ──────────────────────────────────────────────────────────────────


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_es: pd.DataFrame,
    y_es: pd.Series,
    params: dict | None = None,
    verbose: bool = True,
) -> lgb.Booster:
    """Fit LightGBM with early stopping monitored on the Aug hold-out.

    params overrides LGBM_PARAMS (use for quantile models).
    verbose=False silences the per-100-round log (useful in simulations).
    """
    p = params if params is not None else LGBM_PARAMS
    ds_train = lgb.Dataset(X_train, label=y_train)
    ds_es = lgb.Dataset(X_es, label=y_es, reference=ds_train)
    return lgb.train(
        p,
        ds_train,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[ds_es],
        callbacks=[
            lgb.early_stopping(EARLY_STOP_PATIENCE, verbose=False),
            lgb.log_evaluation(100 if verbose else 0),
        ],
    )


# ── reporting ─────────────────────────────────────────────────────────────────


def report_row(
    label: str,
    actual: pd.Series,
    preds: pd.Series,
    outlier: pd.Series,
    seen: pd.Series,
) -> dict:
    """Print headline + clean breakdown. Return metrics dict for the summary table."""
    clean = ~outlier
    unseen = ~seen

    print("\n  Headline (all rows):")
    print_metrics(f"    Overall ({label})", actual, preds)
    print_metrics("      Seen lanes", actual[seen], preds[seen])
    if unseen.sum():
        print_metrics("      Unseen lanes", actual[unseen], preds[unseen])

    print("  Clean (outlier rows excluded):")
    print_metrics(f"    Overall ({label})", actual[clean], preds[clean])
    print_metrics("      Seen lanes", actual[seen & clean], preds[seen & clean])
    if (unseen & clean).sum():
        print_metrics("      Unseen lanes", actual[unseen & clean], preds[unseen & clean])

    return compute_metrics(actual, preds)


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    print("Loading and cleaning data...")
    raw = apply_base_cleaning(load_train())

    train_raw = raw[raw["date"] <= TRAIN_END].copy()   # Jan-Aug
    val = raw[raw["date"] >= VAL_START].copy()          # Sep-Oct (outliers kept)

    train = drop_target_outliers(train_raw)
    print(f"  Train (Jan-Aug clean): {len(train):,} rows")
    print(f"  Val  (Sep-Oct):        {len(val):,} rows")

    # Target encodings from Jan-Aug clean training data only.
    # Note: Aug rows are used both in encodings and in early stopping monitoring,
    # a small approximation that rolling-fold CV (step 5) will eliminate.
    encodings = compute_target_encodings(train)

    # LightGBM early-stopping split: gradient updates on Jan-Jul, monitor on Aug.
    # Keeps Sep-Oct entirely out of model selection.
    lgbm_train = train[train["date"] <= LGBM_TRAIN_END].copy()
    lgbm_es = train[train["date"] >= LGBM_EARLY_STOP_START].copy()
    print(
        f"  LightGBM train (Jan-Jul): {len(lgbm_train):,}  |"
        f"  early-stop (Aug): {len(lgbm_es):,}"
    )

    # Seen/unseen lane mask for validation (computed from Jan-Aug training set)
    lane_set = set(zip(train["lane"], train["equipment"]))
    seen = pd.Series(
        [(ln, eq) in lane_set for ln, eq in zip(val["lane"], val["equipment"])],
        index=val.index,
    )

    # Baseline predictions define the outlier mask (consistent across all models)
    lane_rpm, equip_rpm = build_rpm_lookups(train)
    baseline_preds, _ = predict_baseline(val, lane_rpm, equip_rpm)
    outlier = flag_val_outliers(val["posted_rate"], baseline_preds)
    print(
        f"  Val outlier rows (actual/baseline outside [0.5, 2.0]): "
        f"{outlier.sum():,} ({outlier.mean() * 100:.1f}%)"
    )

    # ── Run four experiments ──────────────────────────────────────────────────
    experiments = [
        ("rpm", True),
        ("rpm", False),
        ("log_rate", True),
        ("log_rate", False),
    ]

    summary: list[dict] = []

    for target, with_qs in experiments:
        qs_label = "qs=yes" if with_qs else "qs=no"
        label = f"lgbm  target={target}  {qs_label}"
        print(f"\n{'='*60}")
        print(f"Training: target={target}  quote_signal={with_qs}")
        print(f"{'='*60}")

        X_train = build_features(lgbm_train, encodings, with_quote_signal=with_qs)
        X_es = build_features(lgbm_es, encodings, with_quote_signal=with_qs)
        X_val = build_features(val, encodings, with_quote_signal=with_qs)

        y_train = get_target(lgbm_train, target)
        y_es = get_target(lgbm_es, target)

        model = train_lgbm(X_train, y_train, X_es, y_es)
        preds = predict_rate(model, X_val, val["distance"], target)

        m = report_row(label, val["posted_rate"], preds, outlier, seen)
        summary.append(
            {
                "label": label,
                "target": target,
                "with_qs": with_qs,
                "MAE": m["MAE"],
                "RMSE": m["RMSE"],
                "MAPE%": m["MAPE%"],
                "MAE_clean": compute_metrics(
                    val.loc[~outlier, "posted_rate"], preds[~outlier]
                )["MAE"],
                "preds": preds,
                "model": model,
                "X_val": X_val,
            }
        )

    # ── Comparison summary table ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("COMPARISON TABLE — Sep-Oct validation")
    print("=" * 70)

    # Baseline metrics
    bm = compute_metrics(val["posted_rate"], baseline_preds)
    bm_clean = compute_metrics(val.loc[~outlier, "posted_rate"], baseline_preds[~outlier])
    print(
        f"\n  {'Model':<42s}  {'MAE':>6s}  {'RMSE':>6s}  {'MAPE':>5s}"
        f"  {'MAE(clean)':>10s}"
    )
    print(f"  {'-'*42}  {'-'*6}  {'-'*6}  {'-'*5}  {'-'*10}")
    print(
        f"  {'Baseline (lane median RPM)':<42s}  "
        f"${bm['MAE']:>5,.0f}  ${bm['RMSE']:>5,.0f}  {bm['MAPE%']:>4.1f}%  "
        f"  ${bm_clean['MAE']:>5,.0f}"
    )
    for row in summary:
        print(
            f"  {row['label']:<42s}  "
            f"${row['MAE']:>5,.0f}  ${row['RMSE']:>5,.0f}  {row['MAPE%']:>4.1f}%  "
            f"  ${row['MAE_clean']:>5,.0f}"
        )

    # ── Best model: detailed breakdown ───────────────────────────────────────
    best_row = min(summary, key=lambda r: r["MAE"])
    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_row['label']}")
    print(f"{'='*70}")
    report_row(
        best_row["label"],
        val["posted_rate"],
        best_row["preds"],
        outlier,
        seen,
    )

    # ── quote_signal verdict ──────────────────────────────────────────────────
    target_winner = best_row["target"]
    qs_yes = next(r for r in summary if r["target"] == target_winner and r["with_qs"])
    qs_no = next(r for r in summary if r["target"] == target_winner and not r["with_qs"])
    delta = qs_yes["MAE"] - qs_no["MAE"]
    verdict = "KEEP" if delta < 0 else "DROP"
    print(
        f"\nquote_signal verdict ({target_winner} target):"
        f"  with=${qs_yes['MAE']:,.0f}  without=${qs_no['MAE']:,.0f}"
        f"  delta=${delta:+,.0f}  → {verdict}"
    )

    # ── Top 10 feature importances ────────────────────────────────────────────
    print("\nTop 10 feature importances (gain) for best model:")
    importance = pd.Series(
        best_row["model"].feature_importance(importance_type="gain"),
        index=best_row["X_val"].columns,
    ).sort_values(ascending=False)
    for i, (feat, imp) in enumerate(importance.head(10).items(), 1):
        pct = imp / importance.sum() * 100
        print(f"  {i:2d}. {feat:<25s}  {imp:>12,.0f}  ({pct:.1f}%)")


if __name__ == "__main__":
    main()
