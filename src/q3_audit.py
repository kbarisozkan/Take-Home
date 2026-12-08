"""Q3a - California Housing audit (after src.q3_data).

Usage:
    python -m src.q3_audit

Scopes: "full" = feature-only checks on all rows (no target values); "train" = every
target-based or decision-relevant statistic, computed on the training partition only.
The test partition's target is never read here.

Outputs
    results/tables/q3_split_sizes.csv
    results/tables/q3_audit.csv                 long format: scope, section, variable, metric, value
    results/tables/q3_correlation_train.csv     Pearson correlations (features + target), train
    results/tables/q3_vif_train.csv             variance inflation factors, train
    results/figures/q3_target_distribution.png
    results/figures/q3_feature_outliers.png
    results/figures/q3_correlation_heatmap.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import (
    FIGURES_DIR, Q3_FEATURES, Q3_TARGET, Q3_TARGET_CAP, Q3_TARGET_UNIT, TABLES_DIR,
)
from src.plotting import COLORS, style_axes
from src.q3_data import get_q3_partition, load_q3_raw, load_q3_splits

OUTLIER_FEATURES = ["AveRooms", "AveOccup", "Population"]


class Audit:
    def __init__(self):
        self.rows = []

    def add(self, scope, section, variable, metric, value):
        if isinstance(value, (np.floating, float)):
            value = round(float(value), 6)
        elif isinstance(value, (np.integer, np.bool_)):
            value = value.item()
        self.rows.append({"scope": scope, "section": section, "variable": variable,
                          "metric": metric, "value": value})


def vif_table(X):
    rows = []
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        rows.append({"feature": c, "r2_on_other_features": r2,
                     "vif": 1.0 / (1.0 - r2) if r2 < 1 else np.inf})
    return pd.DataFrame(rows).sort_values("vif", ascending=False)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_q3_raw()
    sp = load_q3_splits()
    X_tr, y_tr = get_q3_partition("train")
    X_val, y_val = get_q3_partition("val")
    a = Audit()

    # split sizes (target statistics only for train / validation)
    rows = []
    for name, y in (("train", y_tr), ("val", y_val)):
        rows.append({"partition": name, "n": len(y), "fraction": len(y) / len(df),
                     "target_mean": y.mean(), "target_std": y.std(ddof=1), "target_median": np.median(y),
                     "n_at_cap": int(np.isclose(y, Q3_TARGET_CAP).sum()),
                     "pct_at_cap": np.isclose(y, Q3_TARGET_CAP).mean() * 100})
    rows.append({"partition": "test", "n": len(sp["test"]), "fraction": len(sp["test"]) / len(df)})
    pd.DataFrame(rows).to_csv(TABLES_DIR / "q3_split_sizes.csv", index=False)

    # full scope: features only
    F = df[Q3_FEATURES]
    a.add("full", "dataset", "-", "n_rows", len(df))
    a.add("full", "dataset", "-", "n_features", len(Q3_FEATURES))
    a.add("full", "dataset", "-", "target", f"{Q3_TARGET} ({Q3_TARGET_UNIT})")
    for c in Q3_FEATURES + [Q3_TARGET]:
        a.add("full", "missing", c, "n_missing", int(df[c].isna().sum()))
        a.add("full", "type", c, "dtype", str(df[c].dtype))
    a.add("full", "duplicates", "features", "n_duplicate_rows", int(F.duplicated().sum()))
    a.add("full", "duplicates", "features+target", "n_duplicate_rows", int(df.duplicated().sum()))
    a.add("full", "duplicates", "Latitude+Longitude", "n_rows_sharing_coordinates",
          int(F.duplicated(subset=["Latitude", "Longitude"], keep=False).sum()))

    # train scope: target
    ys = pd.Series(y_tr)
    for m, v in (("min", ys.min()), ("q01", ys.quantile(0.01)), ("q25", ys.quantile(0.25)),
                 ("median", ys.median()), ("mean", ys.mean()), ("q75", ys.quantile(0.75)),
                 ("q99", ys.quantile(0.99)), ("max", ys.max()), ("std", ys.std()),
                 ("skewness", ys.skew()), ("kurtosis", ys.kurt())):
        a.add("train", "target_distribution", Q3_TARGET, m, v)
    cap = np.isclose(y_tr, Q3_TARGET_CAP)
    a.add("train", "target_cap", Q3_TARGET, "cap_value", Q3_TARGET_CAP)
    a.add("train", "target_cap", Q3_TARGET, "n_at_cap", int(cap.sum()))
    a.add("train", "target_cap", Q3_TARGET, "pct_at_cap", cap.mean() * 100)
    a.add("train", "target_cap", Q3_TARGET, "next_largest_value", ys[~cap].max())
    a.add("val", "target_cap", Q3_TARGET, "n_at_cap", int(np.isclose(y_val, Q3_TARGET_CAP).sum()))
    a.add("train", "feature_cap", "HouseAge", "n_eq_max_52", int((X_tr["HouseAge"] == 52).sum()))
    a.add("train", "feature_cap", "MedInc", "n_eq_max_15.0001", int(np.isclose(X_tr["MedInc"], 15.0001).sum()))

    # train scope: features / outliers
    for c in Q3_FEATURES:
        s = X_tr[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        mild = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        extreme = (s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)
        for m, v in (("min", s.min()), ("q01", s.quantile(0.01)), ("median", s.median()),
                     ("q99", s.quantile(0.99)), ("q999", s.quantile(0.999)), ("max", s.max()),
                     ("skewness", s.skew()), ("n_iqr_1.5", int(mild.sum())),
                     ("pct_iqr_1.5", mild.mean() * 100), ("n_iqr_3", int(extreme.sum())),
                     ("max_over_q99", s.max() / s.quantile(0.99))):
            a.add("train", "feature_outliers", c, m, v)
    for c, thr in (("AveRooms", 20), ("AveOccup", 10), ("Population", 10000), ("AveBedrms", 5)):
        a.add("train", "feature_outliers", c, f"n_gt_{thr}", int((X_tr[c] > thr).sum()))

    corr = pd.concat([X_tr, pd.Series(y_tr, name=Q3_TARGET)], axis=1).corr()
    corr.to_csv(TABLES_DIR / "q3_correlation_train.csv")
    sp_corr = pd.concat([X_tr, pd.Series(y_tr, name=Q3_TARGET)], axis=1).corr(method="spearman")
    for a1, a2 in (("AveRooms", "AveBedrms"), ("Latitude", "Longitude"), ("MedInc", "AveRooms")):
        a.add("train", "correlation", f"{a1}~{a2}", "pearson", corr.loc[a1, a2])
        a.add("train", "correlation", f"{a1}~{a2}", "spearman", sp_corr.loc[a1, a2])
    for c in Q3_FEATURES:
        a.add("train", "target_association", c, "pearson_with_target", corr.loc[c, Q3_TARGET])
        a.add("train", "target_association", c, "spearman_with_target", sp_corr.loc[c, Q3_TARGET])
    vif = vif_table(X_tr)
    vif.to_csv(TABLES_DIR / "q3_vif_train.csv", index=False)
    for _, r in vif.iterrows():
        a.add("train", "vif", r["feature"], "vif", r["vif"])
    pd.DataFrame(a.rows).to_csv(TABLES_DIR / "q3_audit.csv", index=False)

    plot_target(y_tr)
    plot_outliers(X_tr)
    plot_heatmap(corr)
    print(pd.DataFrame(a.rows).to_string(index=False))
    print(vif.to_string(index=False))


def plot_target(y):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(y, bins=60, color=COLORS["valid"], edgecolor="white", linewidth=0.4)
    cap_n = int(np.isclose(y, Q3_TARGET_CAP).sum())
    axes[0].axvline(Q3_TARGET_CAP, color=COLORS["invalid"], linestyle="--", linewidth=1.2)
    axes[0].annotate(f"cap {Q3_TARGET_CAP} (n={cap_n})", (Q3_TARGET_CAP, axes[0].get_ylim()[1] * 0.9),
                     xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=8,
                     color=COLORS["invalid"])
    axes[0].set(xlabel=f"{Q3_TARGET} ({Q3_TARGET_UNIT})", ylabel="count")
    axes[0].set_title("Target distribution – training partition", loc="left", fontsize=10)
    axes[1].hist(np.log(y), bins=60, color=COLORS["alt"], edgecolor="white", linewidth=0.4)
    axes[1].set(xlabel=f"log({Q3_TARGET})", ylabel="count")
    axes[1].set_title("log target – training partition", loc="left", fontsize=10)
    for ax in axes:
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q3_target_distribution.png", dpi=200)
    plt.close(fig)


def plot_outliers(X):
    fig, axes = plt.subplots(1, len(OUTLIER_FEATURES), figsize=(13, 3.6))
    for ax, c in zip(axes, OUTLIER_FEATURES):
        s = X[c]
        q1, q3 = s.quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1)
        ax.boxplot(s, orientation="horizontal", widths=0.5, flierprops={"markersize": 2.5, "alpha": 0.4},
                   medianprops={"color": COLORS["text"]})
        ax.set_xscale("log")
        ax.set_yticks([])
        ax.set_xlabel(f"{c} (log scale)")
        ax.set_title(f"{c}: {int((s > hi).sum())} rows above Q3+1.5·IQR, max {s.max():,.1f}",
                     loc="left", fontsize=9)
        style_axes(ax, grid_axis="x")
    fig.suptitle("Q3a outliers – training partition", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURES_DIR / "q3_feature_outliers.png", dpi=200)
    plt.close(fig)


def plot_heatmap(corr):
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    n = len(corr)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), corr.index, fontsize=8)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else COLORS["text"])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("Q3a correlation matrix – training partition", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q3_correlation_heatmap.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
