"""Analysis: quote_signal regime verification and rolling-fold model comparison.

Usage (from project root):
    python -m src.analysis
"""

import numpy as np
import pandas as pd

from src.baseline import (
    build_rpm_lookups,
    compute_metrics,
    flag_val_outliers,
    predict_baseline,
)
from src.config import BLEND_THRESHOLD
from src.data import apply_base_cleaning, drop_target_outliers, load_train, load_validation
from src.features import build_features, compute_target_encodings
from src.train import get_target, predict_rate, train_lgbm

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
    9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

# Rolling time folds: (label, grad_end, es_start, eval_start, eval_end).
# Each fold trains on [start, grad_end], early-stops on [es_start, eval_start),
# and evaluates on [eval_start, eval_end].  Aug is the key fold: same quote_signal
# regime as Nov-Dec and captures the market cooling (index ~1.20 -> ~0.98).
FOLDS = [
    ("Jul", "2025-05-31", "2025-06-01", "2025-07-01", "2025-07-31"),
    ("Aug", "2025-06-30", "2025-07-01", "2025-08-01", "2025-08-31"),
    ("Sep", "2025-07-31", "2025-08-01", "2025-09-01", "2025-09-30"),
    ("Oct", "2025-08-31", "2025-09-01", "2025-10-01", "2025-10-31"),
]


def quote_signal_regime_table(train_clean: pd.DataFrame, out_of_sample: pd.DataFrame) -> pd.DataFrame:
    """Per-month corr(quote_signal, lane+equip median RPM from Jan-Aug training).

    Uses training medians as y, so it works on any rows without labels.
    out_of_sample = Sep-Oct and Nov-Dec rows to append to the table.
    Returns a DataFrame with columns: month, month_name, n_seen, corr.
    """
    lane_med = (
        train_clean.groupby(["lane", "equipment"])
        .apply(
            lambda g: (g["posted_rate"] / g["distance"]).median(),
            include_groups=False,
        )
    )

    def corr_for_df(df):
        mi = pd.MultiIndex.from_arrays([df["lane"], df["equipment"]])
        df = df.copy()
        df["lane_med_rpm"] = lane_med.reindex(mi).values
        seen = df.dropna(subset=["lane_med_rpm", "quote_signal"])
        if len(seen) < 10:
            return pd.Series({"n_seen": len(seen), "corr": float("nan")})
        return pd.Series(
            {"n_seen": len(seen), "corr": seen["quote_signal"].corr(seen["lane_med_rpm"])}
        )

    all_rows = pd.concat(
        [train_clean[["date", "lane", "equipment", "quote_signal"]], out_of_sample],
        ignore_index=True,
    )
    result = (
        all_rows.groupby(all_rows["date"].dt.month)
        .apply(corr_for_df, include_groups=False)
        .reset_index()
        .rename(columns={"date": "month"})
    )
    result["month_name"] = result["month"].map(MONTH_NAMES)
    result["corr"] = result["corr"].round(3)
    return result[["month", "month_name", "n_seen", "corr"]]


def fold_metrics(
    label: str, actual: pd.Series, predicted: pd.Series, outlier: pd.Series
) -> dict:
    """Return {label, n, n_clean, MAE_all, MAE_clean} for one model on one fold."""
    clean = ~outlier
    m_all = compute_metrics(actual, predicted)
    m_clean = compute_metrics(actual[clean], predicted[clean])
    return {
        "label": label,
        "n": len(actual),
        "n_clean": int(clean.sum()),
        "MAE_all": m_all["MAE"],
        "MAE_clean": m_clean["MAE"],
    }


def blend_predictions(
    val: pd.DataFrame,
    baseline_preds: pd.Series,
    lgbm_preds: pd.Series,
    train: pd.DataFrame,
    threshold: int = BLEND_THRESHOLD,
) -> tuple[pd.Series, pd.Series]:
    """Use baseline for lanes with >= threshold training loads, LightGBM otherwise.

    Returns (blended_preds, use_baseline_mask).
    """
    lane_counts = train.groupby(["lane", "equipment"]).size()
    mi = pd.MultiIndex.from_arrays([val["lane"], val["equipment"]])
    counts = lane_counts.reindex(mi).fillna(0).values
    use_baseline = counts >= threshold
    blended = np.where(use_baseline, baseline_preds.values, lgbm_preds.values)
    return (
        pd.Series(blended, index=val.index),
        pd.Series(use_baseline.astype(bool), index=val.index),
    )


def market_adjusted(
    baseline_preds: pd.Series, val_market_index: pd.Series, train_market_mean: float
) -> pd.Series:
    """Scale baseline predictions by market_index ratio.

    Lane RPM was estimated when market_index ≈ train_market_mean.
    Multiplying by (current / train) adjusts for a cooler or hotter market.
    """
    return baseline_preds * (val_market_index / train_market_mean)


def run_fold(
    raw: pd.DataFrame,
    label: str,
    grad_end: str,
    es_start: str,
    eval_start: str,
    eval_end: str,
) -> list[dict]:
    """Evaluate Baseline, LGBM no-qs, Blend, Mkt-adj base, Mkt-adj blend on one fold.

    Gradient + ES data are cleaned together (matches train.py behaviour).
    Eval keeps outliers so the error metrics stay honest.
    Returns a list of metric dicts (one per model) with an added 'fold' key.
    """
    pre_eval_raw = raw[raw["date"] < eval_start].copy()
    pre_eval_clean = drop_target_outliers(pre_eval_raw)
    grad = pre_eval_clean[pre_eval_clean["date"] <= grad_end].copy()
    es   = pre_eval_clean[pre_eval_clean["date"] >= es_start].copy()

    eval_df = raw[(raw["date"] >= eval_start) & (raw["date"] <= eval_end)].copy()

    # Encodings from gradient data only (not ES), consistent with train.py
    encodings = compute_target_encodings(grad)

    # Baseline (lane + equip medians from gradient data)
    lane_rpm, equip_rpm = build_rpm_lookups(grad)
    base_preds, _ = predict_baseline(eval_df, lane_rpm, equip_rpm)
    outlier = flag_val_outliers(eval_df["posted_rate"], base_preds)

    # Market-adjusted baseline
    train_mkt_mean = grad["market_index"].mean()
    mkt_base = market_adjusted(base_preds, eval_df["market_index"], train_mkt_mean)

    # LightGBM no-qs
    X_grad = build_features(grad,    encodings, with_quote_signal=False)
    X_es   = build_features(es,      encodings, with_quote_signal=False)
    X_eval = build_features(eval_df, encodings, with_quote_signal=False)
    model      = train_lgbm(X_grad, get_target(grad, "rpm"), X_es, get_target(es, "rpm"))
    lgbm_preds = predict_rate(model, X_eval, eval_df["distance"], "rpm")

    # Blend (baseline for lanes with ≥ threshold gradient loads, LGBM otherwise)
    blend_preds, use_base = blend_predictions(eval_df, base_preds, lgbm_preds, grad)

    # Market-adj blend: replace the baseline slots with market-adjusted baseline
    mkt_blend = lgbm_preds.copy()
    mkt_blend[use_base] = mkt_base[use_base]

    actual = eval_df["posted_rate"]
    rows = []
    for name, preds in [
        ("Baseline",      base_preds),
        ("LGBM no-qs",    lgbm_preds),
        ("Blend",         blend_preds),
        ("Mkt-adj base",  mkt_base),
        ("Mkt-adj blend", mkt_blend),
    ]:
        row = fold_metrics(name, actual, preds, outlier)
        row["fold"] = label
        rows.append(row)

    return rows


def main() -> None:
    print("Loading data...")
    raw = apply_base_cleaning(load_train())
    nov_dec_raw = apply_base_cleaning(load_validation())

    # ── 1. quote_signal regime table ─────────────────────────────────────────
    print("\n=== quote_signal regime: corr(qs, lane_med_rpm) per month ===")
    train_for_corr = raw[raw["date"] <= "2025-08-31"].copy()
    sep_oct = raw[raw["date"] >= "2025-09-01"][["date", "lane", "equipment", "quote_signal"]].copy()
    nov_dec = nov_dec_raw[["date", "lane", "equipment", "quote_signal"]].copy()
    out_of_sample = pd.concat([sep_oct, nov_dec], ignore_index=True)
    print(quote_signal_regime_table(train_for_corr, out_of_sample).to_string(index=False))

    # ── 2. Rolling folds ─────────────────────────────────────────────────────
    all_rows: list[dict] = []
    for label, grad_end, es_start, eval_start, eval_end in FOLDS:
        print(f"\n--- Fold {label} (grad<={grad_end}, ES {es_start} to {eval_start}) ---")
        all_rows.extend(run_fold(raw, label, grad_end, es_start, eval_start, eval_end))

    df = pd.DataFrame(all_rows)

    # ── 3. Rolling-fold MAE tables ────────────────────────────────────────────
    model_order = ["Baseline", "LGBM no-qs", "Blend", "Mkt-adj base", "Mkt-adj blend"]
    fold_order  = ["Jul", "Aug", "Sep", "Oct"]

    def print_mae_table(metric: str, title: str) -> None:
        print(f"\n=== {title} ===")
        header = f"  {'Model':<16s}" + "".join(f"  {f:>7s}" for f in fold_order) + f"  {'Avg':>7s}"
        print(header)
        print("  " + "-" * 16 + ("  " + "-" * 7) * 5)
        for model in model_order:
            sub = df[df["label"] == model]
            maes = []
            for fold in fold_order:
                r = sub[sub["fold"] == fold]
                maes.append(r[metric].values[0] if len(r) else float("nan"))
            avg = sum(maes) / len(maes)
            print(
                f"  {model:<16s}"
                + "".join(f"  ${m:>5,.0f}" for m in maes)
                + f"  ${avg:>5,.0f}"
            )

    print_mae_table("MAE_clean", "Rolling-fold MAE, clean rows (outliers excluded)")
    print_mae_table("MAE_all",   "Rolling-fold MAE, all rows including outliers")

    # Market index shift — why the adjustment matters
    print("\n--- Market index: training mean vs eval mean per fold ---")
    for label, grad_end, es_start, eval_start, eval_end in FOLDS:
        grad_mkt = raw[raw["date"] <= grad_end]["market_index"].mean()
        eval_mkt = raw[(raw["date"] >= eval_start) & (raw["date"] <= eval_end)]["market_index"].mean()
        print(
            f"  {label}: train={grad_mkt:.3f}  eval={eval_mkt:.3f}"
            f"  ratio={eval_mkt / grad_mkt:.3f}"
        )


if __name__ == "__main__":
    main()
