"""Analysis: quote_signal regime check, per-month MAE, seen/unseen, blend test.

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
    print_metrics,
)
from src.config import (
    AUG_CHECK_ES_START,
    AUG_CHECK_EVAL_END,
    AUG_CHECK_EVAL_START,
    AUG_CHECK_TRAIN_END,
    BLEND_THRESHOLD,
    LGBM_EARLY_STOP_START,
    LGBM_TRAIN_END,
    TRAIN_END,
    VAL_START,
)
from src.data import (
    apply_base_cleaning,
    drop_target_outliers,
    load_train,
    load_validation,
)
from src.features import build_features, compute_target_encodings
from src.train import (
    get_target,
    predict_rate,
    train_lgbm,
)

MONTH_NAMES = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
               7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}


# ── 1. quote_signal regime table ─────────────────────────────────────────────


def quote_signal_regime_table(train_clean: pd.DataFrame, out_of_sample: pd.DataFrame) -> pd.DataFrame:
    """Per-month corr(quote_signal, lane+equip median RPM from Jan-Aug training).

    Uses training medians as y, so it works on any rows without labels.
    out_of_sample = Sep-Oct and Nov-Dec rows to append to the table.
    Returns a DataFrame with columns: month, n_seen, corr.
    """
    # Build lane+equip median RPM from training (Jan-Aug clean)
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

    # Months 1-10 from train_test.csv (after base cleaning, no outlier removal
    # so we include all months including Sep-Oct rows from the raw clean data)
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


# ── 2. Train a pair of models (with + without quote_signal) ──────────────────


def train_model_pair(
    train: pd.DataFrame,
    es: pd.DataFrame,
    encodings: dict,
    target: str = "rpm",
) -> tuple:
    """Return (model_qs, model_no_qs, X_es_qs, X_es_no_qs) for a training/ES split."""
    X_tr_qs = build_features(train, encodings, with_quote_signal=True)
    X_es_qs = build_features(es, encodings, with_quote_signal=True)
    X_tr_no = build_features(train, encodings, with_quote_signal=False)
    X_es_no = build_features(es, encodings, with_quote_signal=False)

    y_tr = get_target(train, target)
    y_es_qs = get_target(es, target)   # same values used twice; named for clarity
    y_es_no = get_target(es, target)

    model_qs = train_lgbm(X_tr_qs, y_tr, X_es_qs, y_es_qs)
    model_no = train_lgbm(X_tr_no, y_tr, X_es_no, y_es_no)
    return model_qs, model_no


# ── 3. Per-month MAE table ────────────────────────────────────────────────────


def per_month_mae_row(
    label: str,
    actual: pd.Series,
    preds: pd.Series,
    outlier: pd.Series,
) -> dict:
    """Return {MAE_all, MAE_clean, n} for one month."""
    clean = ~outlier
    m_all = compute_metrics(actual, preds)
    m_clean = compute_metrics(actual[clean], preds[clean])
    return {
        "label": label,
        "n": len(actual),
        "n_clean": int(clean.sum()),
        "MAE_all": m_all["MAE"],
        "MAE_clean": m_clean["MAE"],
    }


# ── 4. Seen/unseen lane breakdown ─────────────────────────────────────────────


def seen_unseen_table(
    val: pd.DataFrame,
    preds_dict: dict,
    lane_set: set,
    outlier: pd.Series,
) -> pd.DataFrame:
    """Report MAE all + clean for each model, seen and unseen lanes."""
    seen = pd.Series(
        [(ln, eq) in lane_set for ln, eq in zip(val["lane"], val["equipment"])],
        index=val.index,
    )
    clean = ~outlier
    rows = []
    for label, preds in preds_dict.items():
        for subset, mask in [("seen", seen), ("unseen", ~seen)]:
            m_all = compute_metrics(val.loc[mask, "posted_rate"], preds[mask])
            m_clean = compute_metrics(
                val.loc[mask & clean, "posted_rate"], preds[mask & clean]
            )
            rows.append(
                {
                    "model": label,
                    "subset": subset,
                    "n": int(mask.sum()),
                    "MAE_all": m_all["MAE"],
                    "MAE_clean": m_clean["MAE"],
                }
            )
    return pd.DataFrame(rows)


# ── 5. Blend ──────────────────────────────────────────────────────────────────


def blend_predictions(
    val: pd.DataFrame,
    baseline_preds: pd.Series,
    lgbm_preds: pd.Series,
    train: pd.DataFrame,
    threshold: int = BLEND_THRESHOLD,
) -> tuple[pd.Series, pd.Series]:
    """Use baseline for lanes with >= threshold training loads, LightGBM otherwise.

    Returns (blended_preds, use_baseline_mask).
    The blend exploits LightGBM's generalisation on new/sparse lanes while keeping
    the stable lane median for established lanes where it beats LightGBM.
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


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    # ── Load and clean ────────────────────────────────────────────────────────
    print("Loading data...")
    raw = apply_base_cleaning(load_train())
    final_val_raw = apply_base_cleaning(load_validation())   # Nov-Dec, no labels needed here

    # Months 1-10 all rows (no outlier drop) for the correlation table
    # Months 11-12 from validation.csv
    nov_dec = final_val_raw[["date", "lane", "equipment", "quote_signal"]].copy()

    # Clean train (Jan-Aug) for encodings and baseline
    train_raw = raw[raw["date"] <= TRAIN_END].copy()
    train = drop_target_outliers(train_raw)
    val = raw[raw["date"] >= VAL_START].copy()       # Sep-Oct, outliers kept

    # ── 1. quote_signal regime table ─────────────────────────────────────────
    print("\n=== quote_signal regime: corr(qs, lane_med_rpm) per month ===")
    # Sep-Oct rows are in val (train_test.csv); add them so all 12 months appear
    sep_oct_for_corr = val[["date", "lane", "equipment", "quote_signal"]].copy()
    all_extra = pd.concat([sep_oct_for_corr, nov_dec], ignore_index=True)
    regime_table = quote_signal_regime_table(train, all_extra)  # Sep-Oct + Nov-Dec
    print(regime_table.to_string(index=False))

    # ── 2. Build models for three eval windows ───────────────────────────────
    # Window A: Aug regime-check   (train Jan-Jun, early-stop Jul, eval Aug)
    # Window B: Sep main val       (train Jan-Aug, early-stop last-month, eval Sep)
    # Window C: Oct main val       (same models as B, eval Oct)

    print("\n--- Training Aug regime-check models (Jan-Jun train, Jul ES) ---")
    aug_check_train_raw = raw[raw["date"] <= AUG_CHECK_TRAIN_END].copy()
    aug_check_train = drop_target_outliers(aug_check_train_raw)
    aug_check_es = raw[
        (raw["date"] >= AUG_CHECK_ES_START) & (raw["date"] < AUG_CHECK_EVAL_START)
    ].copy()   # Jul
    aug_eval = raw[
        (raw["date"] >= AUG_CHECK_EVAL_START) & (raw["date"] <= AUG_CHECK_EVAL_END)
    ].copy()   # Aug
    aug_encodings = compute_target_encodings(aug_check_train)

    aug_model_qs, aug_model_no = train_model_pair(aug_check_train, aug_check_es, aug_encodings)

    print("\n--- Training Sep-Oct models (Jan-Aug train, same as train.py) ---")
    lgbm_train = train[train["date"] <= LGBM_TRAIN_END].copy()
    lgbm_es = train[train["date"] >= LGBM_EARLY_STOP_START].copy()
    main_encodings = compute_target_encodings(train)

    main_model_qs, main_model_no = train_model_pair(lgbm_train, lgbm_es, main_encodings)

    # ── 3. Build prediction sets ──────────────────────────────────────────────
    # Aug
    X_aug_qs = build_features(aug_eval, aug_encodings, with_quote_signal=True)
    X_aug_no = build_features(aug_eval, aug_encodings, with_quote_signal=False)
    aug_qs_preds = predict_rate(aug_model_qs, X_aug_qs, aug_eval["distance"], "rpm")
    aug_no_preds = predict_rate(aug_model_no, X_aug_no, aug_eval["distance"], "rpm")

    aug_lane_rpm, aug_equip_rpm = build_rpm_lookups(aug_check_train)
    aug_base_preds, _ = predict_baseline(aug_eval, aug_lane_rpm, aug_equip_rpm)
    aug_outlier = flag_val_outliers(aug_eval["posted_rate"], aug_base_preds)

    # Sep
    sep_mask = val["date"].dt.month == 9
    sep_val = val[sep_mask]
    X_sep_qs = build_features(sep_val, main_encodings, with_quote_signal=True)
    X_sep_no = build_features(sep_val, main_encodings, with_quote_signal=False)
    sep_qs_preds = predict_rate(main_model_qs, X_sep_qs, sep_val["distance"], "rpm")
    sep_no_preds = predict_rate(main_model_no, X_sep_no, sep_val["distance"], "rpm")

    main_lane_rpm, main_equip_rpm = build_rpm_lookups(train)
    sep_base_preds, _ = predict_baseline(sep_val, main_lane_rpm, main_equip_rpm)
    sep_outlier = flag_val_outliers(sep_val["posted_rate"], sep_base_preds)

    # Oct
    oct_mask = val["date"].dt.month == 10
    oct_val = val[oct_mask]
    X_oct_qs = build_features(oct_val, main_encodings, with_quote_signal=True)
    X_oct_no = build_features(oct_val, main_encodings, with_quote_signal=False)
    oct_qs_preds = predict_rate(main_model_qs, X_oct_qs, oct_val["distance"], "rpm")
    oct_no_preds = predict_rate(main_model_no, X_oct_no, oct_val["distance"], "rpm")
    oct_base_preds, _ = predict_baseline(oct_val, main_lane_rpm, main_equip_rpm)
    oct_outlier = flag_val_outliers(oct_val["posted_rate"], oct_base_preds)

    # ── 4. Per-month MAE table ────────────────────────────────────────────────
    print("\n=== Per-month MAE (all rows + clean) ===")
    rows = []
    for model, aug_p, sep_p, oct_p in [
        ("Baseline",   aug_base_preds, sep_base_preds, oct_base_preds),
        ("LGBM + qs",  aug_qs_preds,   sep_qs_preds,   oct_qs_preds),
        ("LGBM no qs", aug_no_preds,   sep_no_preds,   oct_no_preds),
    ]:
        for label, actual, preds, outlier in [
            ("Aug (regime)", aug_eval["posted_rate"], aug_p, aug_outlier),
            ("Sep (main)",   sep_val["posted_rate"],  sep_p, sep_outlier),
            ("Oct (main)",   oct_val["posted_rate"],  oct_p, oct_outlier),
        ]:
            r = per_month_mae_row(model, actual, preds, outlier)
            r["month"] = label
            rows.append(r)

    df = pd.DataFrame(rows)
    print(f"\n  {'Model':<12s}  {'Month':<15s}  {'n':>5s}  {'MAE(all)':>9s}  {'MAE(clean)':>10s}")
    print(f"  {'-'*12}  {'-'*15}  {'-'*5}  {'-'*9}  {'-'*10}")
    for _, r in df.iterrows():
        print(
            f"  {r['label']:<12s}  {r['month']:<15s}  {r['n']:>5,}  "
            f"${r['MAE_all']:>7,.0f}  ${r['MAE_clean']:>8,.0f}"
        )

    # ── 5. Seen/unseen lanes on Sep-Oct (no-qs model) ────────────────────────
    print("\n=== Seen vs unseen lanes, Sep-Oct (no-qs model vs baseline) ===")

    # Combine Sep + Oct predictions
    all_val_base = pd.concat([sep_base_preds, oct_base_preds])
    all_val_no_qs = pd.concat([sep_no_preds, oct_no_preds])
    all_outlier = pd.concat([sep_outlier, oct_outlier])

    lane_set = set(zip(train["lane"], train["equipment"]))
    preds_dict = {"Baseline": all_val_base, "LGBM no qs": all_val_no_qs}
    su_df = seen_unseen_table(val, preds_dict, lane_set, all_outlier)

    print(f"\n  {'Model':<12s}  {'Subset':<8s}  {'n':>5s}  {'MAE(all)':>9s}  {'MAE(clean)':>10s}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*5}  {'-'*9}  {'-'*10}")
    for _, r in su_df.iterrows():
        print(
            f"  {r['model']:<12s}  {r['subset']:<8s}  {r['n']:>5,}  "
            f"${r['MAE_all']:>7,.0f}  ${r['MAE_clean']:>8,.0f}"
        )

    # ── 6. Blend test ─────────────────────────────────────────────────────────
    print(f"\n=== Blend test (baseline ≥{BLEND_THRESHOLD} loads, LightGBM no qs otherwise) ===")

    blend_preds, use_base_mask = blend_predictions(val, all_val_base, all_val_no_qs, train)

    n_base = use_base_mask.sum()
    n_lgbm = (~use_base_mask).sum()
    print(f"  Rows using baseline: {n_base:,} ({n_base / len(val) * 100:.1f}%)")
    print(f"  Rows using LightGBM: {n_lgbm:,} ({n_lgbm / len(val) * 100:.1f}%)")

    blend_outlier = all_outlier
    print("\n  Headline (all rows):")
    print_metrics("    Baseline",   val["posted_rate"], all_val_base)
    print_metrics("    LGBM no qs", val["posted_rate"], all_val_no_qs)
    print_metrics("    Blend",      val["posted_rate"], blend_preds)

    clean = ~blend_outlier
    print("\n  Clean (outliers excluded):")
    print_metrics("    Baseline",   val.loc[clean, "posted_rate"], all_val_base[clean])
    print_metrics("    LGBM no qs", val.loc[clean, "posted_rate"], all_val_no_qs[clean])
    print_metrics("    Blend",      val.loc[clean, "posted_rate"], blend_preds[clean])


if __name__ == "__main__":
    main()
