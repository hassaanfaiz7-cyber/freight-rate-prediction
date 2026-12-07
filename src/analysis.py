"""Analysis: error breakdown, new-city simulation, quantile ranges.

Usage (from project root):
    python -m src.analysis
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering — must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from src.baseline import (
    build_rpm_lookups,
    compute_metrics,
    flag_val_outliers,
    predict_baseline,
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
from src.train import LGBM_PARAMS, get_target, predict_rate, train_lgbm

FIGURES_DIR = Path("reports") / "figures"

NEW_CITY_COUNT = 8        # matches the 8 unseen cities in Nov-Dec
NEW_CITY_SEEDS = [42, 123, 456]

QUANTILE_LOW  = 0.10
QUANTILE_HIGH = 0.90

DIST_BINS   = [0, 300, 700, 1500, float("inf")]
DIST_LABELS = ["<300 mi", "300-700 mi", "700-1500 mi", "1500+ mi"]


# ── small helpers ─────────────────────────────────────────────────────────────


def _mae(a: pd.Series, p: pd.Series) -> float:
    return float((a - p).abs().mean())


def group_mae_table(
    actual: pd.Series,
    preds: pd.Series,
    outlier: pd.Series,
    groups: pd.Series,
    sort: bool = True,
) -> pd.DataFrame:
    """Return clean MAE grouped by an arbitrary label series."""
    df = pd.DataFrame({"actual": actual, "pred": preds, "outlier": outlier, "group": groups})
    clean = df[~df["outlier"]]
    rows = []
    for grp, sub in clean.groupby("group", observed=True):
        rows.append({"group": str(grp), "n_clean": len(sub),
                     "MAE_clean": _mae(sub["actual"], sub["pred"])})
    result = pd.DataFrame(rows)
    if sort:
        result = result.sort_values("MAE_clean", ascending=False)
    return result.reset_index(drop=True)


# ── analysis functions ────────────────────────────────────────────────────────


def worst_lanes(
    val: pd.DataFrame,
    preds: pd.Series,
    train: pd.DataFrame,
    outlier: pd.Series,
    n: int = 10,
) -> pd.DataFrame:
    """Return the n lanes with highest clean MAE, with load counts and reason."""
    clean_mask = ~outlier
    df = val[clean_mask].copy()
    df["abs_err"] = (df["posted_rate"] - preds[clean_mask]).abs()

    train_counts = train.groupby(["lane", "equipment"]).size().rename("n_train")
    seen_set = set(zip(train["lane"], train["equipment"]))

    lane_stats = (
        df.groupby(["lane", "equipment"])
        .agg(n_val=("posted_rate", "count"), mean_distance=("distance", "mean"),
             MAE_clean=("abs_err", "mean"))
        .reset_index()
        .sort_values("MAE_clean", ascending=False)
        .head(n)
    )
    lane_stats = lane_stats.merge(train_counts.reset_index(), on=["lane", "equipment"], how="left")
    lane_stats["n_train"] = lane_stats["n_train"].fillna(0).astype(int)

    def reason(row):
        if (row["lane"], row["equipment"]) not in seen_set:
            return "unseen lane — no historical median"
        if row["n_train"] < 5:
            return f"sparse ({row['n_train']} training loads)"
        if row["mean_distance"] < 200:
            return "short haul — high relative rate volatility"
        if row["mean_distance"] > 1500:
            return "long haul — few comparables"
        return "established lane with high intrinsic rate variance"

    lane_stats["reason"] = lane_stats.apply(reason, axis=1)
    return lane_stats


def new_city_simulation(raw: pd.DataFrame) -> pd.DataFrame:
    """Simulate 8 new training cities removed, 3 seeds, evaluate on Sep-Oct.

    Returns per-seed MAE for LGBM and baseline on 'new city' val rows vs the rest.
    This replicates the expected model behaviour on the 8 unseen cities in Nov-Dec.
    """
    train_base = raw[raw["date"] <= TRAIN_END].copy()
    train_full = drop_target_outliers(train_base)
    val        = raw[raw["date"] >= VAL_START].copy()

    all_cities = sorted(set(train_full["pickup"]) | set(train_full["delivery"]))
    rows = []

    for seed in NEW_CITY_SEEDS:
        rng     = np.random.RandomState(seed)
        removed = set(rng.choice(all_cities, size=NEW_CITY_COUNT, replace=False))

        mask_tr  = train_full["pickup"].isin(removed) | train_full["delivery"].isin(removed)
        mask_val = val["pickup"].isin(removed)         | val["delivery"].isin(removed)
        train_red = train_full[~mask_tr].copy()

        if mask_val.sum() == 0:
            continue

        val_new  = val[mask_val]
        val_rest = val[~mask_val]

        enc     = compute_target_encodings(train_red)
        lgbm_tr = train_red[train_red["date"] <= LGBM_TRAIN_END]
        lgbm_es = train_red[train_red["date"] >= LGBM_EARLY_STOP_START]

        X_tr = build_features(lgbm_tr, enc, with_quote_signal=False)
        X_es = build_features(lgbm_es, enc, with_quote_signal=False)
        model = train_lgbm(X_tr, get_target(lgbm_tr, "rpm"),
                           X_es, get_target(lgbm_es, "rpm"), verbose=False)

        X_new  = build_features(val_new,  enc, with_quote_signal=False)
        X_rest = build_features(val_rest, enc, with_quote_signal=False)
        lgbm_new_p  = predict_rate(model, X_new,  val_new["distance"],  "rpm")
        lgbm_rest_p = predict_rate(model, X_rest, val_rest["distance"], "rpm")

        lr, er = build_rpm_lookups(train_red)
        base_new_p,  _ = predict_baseline(val_new,  lr, er)
        base_rest_p, _ = predict_baseline(val_rest, lr, er)

        out_new  = flag_val_outliers(val_new["posted_rate"],  base_new_p)
        out_rest = flag_val_outliers(val_rest["posted_rate"], base_rest_p)
        c_new, c_rest = ~out_new, ~out_rest

        rows.append({
            "seed":        seed,
            "n_new_clean": int(c_new.sum()),
            "lgbm_new":    _mae(val_new.loc[c_new,   "posted_rate"], lgbm_new_p[c_new]),
            "base_new":    _mae(val_new.loc[c_new,   "posted_rate"], base_new_p[c_new]),
            "lgbm_rest":   _mae(val_rest.loc[c_rest, "posted_rate"], lgbm_rest_p[c_rest]),
            "base_rest":   _mae(val_rest.loc[c_rest, "posted_rate"], base_rest_p[c_rest]),
        })

    return pd.DataFrame(rows)


def train_quantile(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_es: pd.DataFrame,
    y_es: pd.Series,
    alpha: float,
):
    """Train a LightGBM quantile model at the given alpha level."""
    params = {**LGBM_PARAMS, "objective": "quantile", "metric": "quantile", "alpha": alpha}
    return train_lgbm(X_train, y_train, X_es, y_es, params=params, verbose=False)


def make_figures(
    val: pd.DataFrame,
    preds: pd.Series,
    baseline_preds: pd.Series,
    outlier: pd.Series,
    seen: pd.Series,
) -> None:
    """Save 3 analysis charts to reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    clean = ~outlier

    # ── Chart 1: MAE by distance band ────────────────────────────────────────
    dist_group = pd.cut(val["distance"], bins=DIST_BINS, labels=DIST_LABELS, right=True)
    lgbm_tbl = group_mae_table(val["posted_rate"], preds,          outlier, dist_group, sort=False)
    base_tbl  = group_mae_table(val["posted_rate"], baseline_preds, outlier, dist_group, sort=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    x, w = np.arange(len(DIST_LABELS)), 0.35
    b1 = ax.bar(x - w / 2, lgbm_tbl["MAE_clean"], w, label="LGBM no-qs", color="#2271B3")
    b2 = ax.bar(x + w / 2, base_tbl["MAE_clean"],  w, label="Baseline",   color="#B39022")
    ax.set_xticks(x)
    ax.set_xticklabels(DIST_LABELS)
    ax.set_xlabel("Distance band")
    ax.set_ylabel("Clean MAE ($)")
    ax.set_title("Error by distance band — Sep-Oct validation")
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1, f"${h:.0f}",
                ha="center", va="bottom", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mae_by_distance_band.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {FIGURES_DIR / 'mae_by_distance_band.png'}")

    # ── Chart 2: MAE by week ──────────────────────────────────────────────────
    df_w = val[clean].copy()
    df_w["pred"]     = preds[clean].values
    df_w["base"]     = baseline_preds[clean].values
    df_w["week"]     = df_w["date"].dt.isocalendar().week.astype(int)
    df_w["err_lgbm"] = (df_w["posted_rate"] - df_w["pred"]).abs()
    df_w["err_base"] = (df_w["posted_rate"] - df_w["base"]).abs()
    weekly = df_w.groupby("week")[["err_lgbm", "err_base"]].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(weekly["week"], weekly["err_lgbm"], marker="o", color="#2271B3", label="LGBM no-qs")
    ax.plot(weekly["week"], weekly["err_base"],  marker="s", color="#B39022",
            linestyle="--", label="Baseline")
    ax.set_xlabel("ISO week (2025)"); ax.set_ylabel("Mean absolute error ($)")
    ax.set_title("Weekly MAE trend — Sep-Oct validation")
    ax.legend()
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mae_by_week.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {FIGURES_DIR / 'mae_by_week.png'}")

    # ── Chart 3: Actual vs predicted scatter (sampled) ────────────────────────
    df_s = val[clean].copy()
    df_s["pred"] = preds[clean].values
    df_s["seen"] = seen[clean].values
    sample = df_s.sample(min(2000, len(df_s)), random_state=SEED)
    s_seen, s_unseen = sample[sample["seen"]], sample[~sample["seen"]]
    mx = max(sample["pred"].max(), sample["posted_rate"].max()) * 1.05

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(s_seen["pred"],   s_seen["posted_rate"],
               alpha=0.3, s=10, color="#2271B3", label=f"Seen ({len(s_seen):,})")
    ax.scatter(s_unseen["pred"], s_unseen["posted_rate"],
               alpha=0.5, s=15, color="#E06C2C", label=f"Unseen ({len(s_unseen):,})")
    ax.plot([0, mx], [0, mx], "k--", linewidth=0.8, label="Perfect")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("Predicted rate ($)"); ax.set_ylabel("Actual rate ($)")
    ax.set_title("Actual vs Predicted — Sep-Oct clean rows (sampled)")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {FIGURES_DIR / 'actual_vs_predicted.png'}")


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    print("Loading data...")
    raw = apply_base_cleaning(load_train())

    train_raw = raw[raw["date"] <= TRAIN_END].copy()
    train     = drop_target_outliers(train_raw)
    val       = raw[raw["date"] >= VAL_START].copy()

    encodings  = compute_target_encodings(train)
    lgbm_train = train[train["date"] <= LGBM_TRAIN_END]
    lgbm_es    = train[train["date"] >= LGBM_EARLY_STOP_START]

    print("\nTraining final LGBM no-qs model (Jan-Jul grad / Aug ES)...")
    X_tr  = build_features(lgbm_train, encodings, with_quote_signal=False)
    X_es  = build_features(lgbm_es,    encodings, with_quote_signal=False)
    X_val = build_features(val,         encodings, with_quote_signal=False)

    model = train_lgbm(X_tr, get_target(lgbm_train, "rpm"), X_es, get_target(lgbm_es, "rpm"))
    preds = predict_rate(model, X_val, val["distance"], "rpm")

    lane_rpm, equip_rpm = build_rpm_lookups(train)
    baseline_preds, _   = predict_baseline(val, lane_rpm, equip_rpm)
    outlier = flag_val_outliers(val["posted_rate"], baseline_preds)
    seen = pd.Series(
        [(ln, eq) in set(zip(train["lane"], train["equipment"]))
         for ln, eq in zip(val["lane"], val["equipment"])],
        index=val.index,
    )

    n_clean = int((~outlier).sum())
    print(f"  Clean MAE: ${_mae(val.loc[~outlier, 'posted_rate'], preds[~outlier]):,.0f}"
          f"  (n={n_clean:,} clean rows, {outlier.sum():,} outliers)")

    # ── 1. Error analysis ─────────────────────────────────────────────────────
    print("\n=== Error analysis (Sep-Oct, LGBM no-qs, clean rows) ===")

    # By equipment
    equip_tbl = group_mae_table(val["posted_rate"], preds, outlier, val["equipment"])
    print("\n  By equipment:")
    print(f"  {'Equipment':<15s}  {'n_clean':>7s}  {'MAE_clean':>9s}")
    for _, r in equip_tbl.iterrows():
        print(f"  {r['group']:<15s}  {r['n_clean']:>7,}  ${r['MAE_clean']:>7,.0f}")

    # By distance band
    dist_group = pd.cut(val["distance"], bins=DIST_BINS, labels=DIST_LABELS, right=True)
    dist_tbl = group_mae_table(val["posted_rate"], preds, outlier, dist_group, sort=False)
    print("\n  By distance band:")
    print(f"  {'Band':<14s}  {'n_clean':>7s}  {'MAE_clean':>9s}")
    for _, r in dist_tbl.iterrows():
        print(f"  {r['group']:<14s}  {r['n_clean']:>7,}  ${r['MAE_clean']:>7,.0f}")

    # Seen vs unseen
    seen_tbl = group_mae_table(val["posted_rate"], preds, outlier,
                               seen.map({True: "seen", False: "unseen"}))
    print("\n  Seen vs unseen:")
    print(f"  {'Subset':<8s}  {'n_clean':>7s}  {'MAE_clean':>9s}")
    for _, r in seen_tbl.iterrows():
        print(f"  {r['group']:<8s}  {r['n_clean']:>7,}  ${r['MAE_clean']:>7,.0f}")

    # 10 worst lanes
    wl = worst_lanes(val, preds, train, outlier, n=10)
    print("\n  10 worst lanes (clean MAE):")
    print(f"  {'Lane':<30s}  {'Equip':<8s}  {'n_val':>5s}  {'n_tr':>5s}  "
          f"{'MAE':>7s}  Reason")
    print("  " + "-" * 85)
    for _, r in wl.iterrows():
        lane_short = (r["lane"][:28] + "..") if len(r["lane"]) > 30 else r["lane"]
        print(f"  {lane_short:<30s}  {r['equipment']:<8s}  {r['n_val']:>5,}  "
              f"{r['n_train']:>5,}  ${r['MAE_clean']:>5,.0f}  {r['reason']}")

    # By week
    df_w = val[~outlier].copy()
    df_w["pred"] = preds[~outlier].values
    df_w["week"] = df_w["date"].dt.isocalendar().week.astype(int)
    weekly = (
        df_w.assign(abs_err=lambda d: (d["posted_rate"] - d["pred"]).abs())
        .groupby("week").agg(n_clean=("posted_rate", "count"), MAE_clean=("abs_err", "mean"))
        .reset_index()
    )
    print("\n  By week:")
    print(f"  {'Week':>4s}  {'n_clean':>7s}  {'MAE_clean':>9s}")
    for _, r in weekly.iterrows():
        print(f"  {int(r['week']):>4d}  {r['n_clean']:>7,}  ${r['MAE_clean']:>7,.0f}")

    # ── 2. Charts ─────────────────────────────────────────────────────────────
    print("\n--- Saving charts ---")
    make_figures(val, preds, baseline_preds, outlier, seen)

    # ── 3. New-city simulation ─────────────────────────────────────────────────
    print(f"\n=== New-city simulation ({NEW_CITY_COUNT} cities removed, {len(NEW_CITY_SEEDS)} seeds) ===")
    nc_df = new_city_simulation(raw)
    print(f"\n  {'Seed':>4s}  {'n_new_clean':>11s}  {'LGBM (new)':>10s}  "
          f"{'Base (new)':>10s}  {'LGBM (rest)':>11s}  {'Base (rest)':>11s}")
    print("  " + "-" * 65)
    for _, r in nc_df.iterrows():
        print(f"  {int(r['seed']):>4d}  {r['n_new_clean']:>11,}  "
              f"${r['lgbm_new']:>8,.0f}  ${r['base_new']:>8,.0f}  "
              f"${r['lgbm_rest']:>9,.0f}  ${r['base_rest']:>9,.0f}")
    avg = nc_df.mean(numeric_only=True)
    print(f"  {'Avg':>4s}  {avg['n_new_clean']:>11.0f}  "
          f"${avg['lgbm_new']:>8,.0f}  ${avg['base_new']:>8,.0f}  "
          f"${avg['lgbm_rest']:>9,.0f}  ${avg['base_rest']:>9,.0f}")

    # ── 4. Quantile models (P10/P90) ──────────────────────────────────────────
    print(f"\n=== Quantile models (P{QUANTILE_LOW * 100:.0f} / P{QUANTILE_HIGH * 100:.0f}) ===")
    print(f"  Training P{QUANTILE_LOW * 100:.0f}...")
    model_p10 = train_quantile(X_tr, get_target(lgbm_train, "rpm"),
                               X_es, get_target(lgbm_es, "rpm"), QUANTILE_LOW)
    print(f"  Training P{QUANTILE_HIGH * 100:.0f}...")
    model_p90 = train_quantile(X_tr, get_target(lgbm_train, "rpm"),
                               X_es, get_target(lgbm_es, "rpm"), QUANTILE_HIGH)

    p10 = predict_rate(model_p10, X_val, val["distance"], "rpm")
    p90 = predict_rate(model_p90, X_val, val["distance"], "rpm")
    # Clip so P10 <= P90 (guards against rare crossing at extremes)
    p10_clipped = pd.Series(np.minimum(p10, p90), index=val.index)
    p90_clipped = pd.Series(np.maximum(p10, p90), index=val.index)

    actual = val["posted_rate"]
    inside     = (actual >= p10_clipped) & (actual <= p90_clipped)
    inside_cln = inside[~outlier]

    coverage     = inside.mean()
    coverage_cln = inside_cln.mean()
    width_all = (p90_clipped - p10_clipped).mean()
    width_cln = (p90_clipped[~outlier] - p10_clipped[~outlier]).mean()

    print(f"\n  All rows:   coverage={coverage * 100:.1f}%  avg width=${width_all:,.0f}")
    print(f"  Clean rows: coverage={coverage_cln * 100:.1f}%  avg width=${width_cln:,.0f}")
    print(f"  (Target coverage ~{(QUANTILE_HIGH - QUANTILE_LOW) * 100:.0f}% for a well-calibrated model)")


if __name__ == "__main__":
    main()
