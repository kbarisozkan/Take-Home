"""Q2e - validation error analysis of the selected Q2 model (no test labels involved).

Usage (after src.q2_evaluate):
    python -m src.q2_errors

Outputs
    results/tables/q2_misclassified_val.csv       every misclassified validation row with all raw
                                                  features, true/predicted class and P(>50K)
    results/tables/q2_error_rates_by_group.csv    FP/FN counts and rates per group
    results/tables/q2_error_summary.csv
    results/figures/q2_error_rates_by_group.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, TABLES_DIR, TARGET_COL
from src.data import load_raw, load_splits
from src.metrics import CLASS_NAMES
from src.plotting import COLORS, style_axes
from src.q2_common import MODEL_LABELS, PRED_DIR, load_selection

HOURS_BINS = [0, 34, 40, 50, 200]
HOURS_LABELS = ["<=34", "35-40", "41-50", ">50"]
GROUP_VARS = ["education-num", "marital-status", "occupation", "hours-per-week (binned)", "capital-gain>0"]


def group_columns(raw):
    g = pd.DataFrame(index=raw.index)
    g["education-num"] = raw["education-num"].astype(int)
    g["marital-status"] = raw["marital-status"].fillna("Missing")
    g["occupation"] = raw["occupation"].fillna("Missing")
    g["hours-per-week (binned)"] = pd.cut(raw["hours-per-week"], HOURS_BINS, labels=HOURS_LABELS)
    g["capital-gain>0"] = np.where(raw["capital-gain"] > 0, "yes", "no")
    return g


def rates_by_group(groups, y, pred, proba):
    total_fp = int(((pred == 1) & (y == 0)).sum())
    total_fn = int(((pred == 0) & (y == 1)).sum())
    rows = []
    for var in GROUP_VARS:
        for level, idx in groups.groupby(var, sort=True, observed=True).groups.items():
            yy, pp = y[idx], pred[idx]
            n_pos, n_neg = int(yy.sum()), int(len(yy) - yy.sum())
            fp = int(((pp == 1) & (yy == 0)).sum())
            fn = int(((pp == 0) & (yy == 1)).sum())
            rows.append({"group_variable": var, "group": level, "n": len(yy), "n_pos_gt50K": n_pos,
                         "n_neg_le50K": n_neg, "pos_rate": yy.mean(),
                         "pred_pos_rate": pp.mean(), "mean_proba_gt50K": proba[idx].mean(),
                         "fp": fp, "fn": fn,
                         "fpr": fp / n_neg if n_neg else np.nan, "fnr": fn / n_pos if n_pos else np.nan,
                         "error_rate": (fp + fn) / len(yy),
                         "share_of_all_fp": fp / total_fp if total_fp else np.nan,
                         "share_of_all_fn": fn / total_fn if total_fn else np.nan})
    return pd.DataFrame(rows)


def plot_groups(tab, model_label):
    n_levels = [int((tab["group_variable"] == v).sum()) for v in GROUP_VARS]
    fig, axes = plt.subplots(len(GROUP_VARS), 1, figsize=(10, 0.36 * sum(n_levels) + 3.5),
                             sharex=True, gridspec_kw={"height_ratios": n_levels})
    for ax, var in zip(axes, GROUP_VARS):
        d = tab[tab["group_variable"] == var].reset_index(drop=True)
        y = np.arange(len(d))
        ax.barh(y - 0.2, d["fpr"], height=0.38, color=COLORS["alt"], label="FPR = FP / n(<=50K)")
        ax.barh(y + 0.2, d["fnr"], height=0.38, color=COLORS["valid"], label="FNR = FN / n(>50K)")
        ax.set_yticks(y, [f"{g} (n={n})" for g, n in zip(d["group"], d["n"])], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(var, loc="left", fontsize=10)
        style_axes(ax, grid_axis="x")
    axes[-1].set_xlabel("rate on validation")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Q2e validation FP/FN rates by group – {model_label} (threshold 0.5)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(FIGURES_DIR / "q2_error_rates_by_group.png", dpi=200)
    plt.close(fig)


def main():
    sel = load_selection()
    name, t = sel["selected_model"], sel["threshold"]
    val = pd.read_csv(PRED_DIR / "q2_val_predictions.csv")
    raw = load_raw()
    sp = load_splits()
    assert (val["raw_index"].to_numpy() == sp["val"]).all()
    raw_val = raw.iloc[sp["val"]].reset_index(drop=True)

    y = val["y_true"].to_numpy()
    proba = val[f"{name}_proba"].to_numpy()
    pred = (proba >= t).astype(int)
    wrong = pred != y

    mis = raw_val.loc[wrong].copy()
    mis.insert(0, "raw_index", val.loc[wrong, "raw_index"].to_numpy())
    mis.insert(1, "val_row", np.flatnonzero(wrong))
    mis = mis.rename(columns={TARGET_COL: "class_raw"})
    mis["true_class"] = [CLASS_NAMES[v] for v in y[wrong]]
    mis["predicted_class"] = [CLASS_NAMES[v] for v in pred[wrong]]
    mis["proba_gt50K"] = proba[wrong]
    mis["error_type"] = np.where(pred[wrong] == 1, "FP", "FN")
    mis["distance_from_threshold"] = np.abs(proba[wrong] - t)
    mis["model"] = name
    mis = mis.sort_values("distance_from_threshold", ascending=False)
    mis.to_csv(TABLES_DIR / "q2_misclassified_val.csv", index=False)

    tab = rates_by_group(group_columns(raw_val), y, pred, proba)
    tab.insert(0, "model", name)
    tab.to_csv(TABLES_DIR / "q2_error_rates_by_group.csv", index=False)
    plot_groups(tab, MODEL_LABELS[name])

    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    dist = np.abs(proba[wrong] - t)
    summary = pd.DataFrame([{
        "model": name, "threshold": t, "n_val": len(y), "n_misclassified": int(wrong.sum()),
        "fp": fp, "fn": fn, "fpr": fp / (y == 0).sum(), "fnr": fn / (y == 1).sum(),
        "n_errors_proba_within_0.1_of_threshold": int((dist <= 0.1).sum()),
        "n_errors_proba_beyond_0.4_of_threshold": int((dist > 0.4).sum()),
        "fn_with_capital_gain_99999": int(((raw_val["capital-gain"] == 99999).to_numpy()
                                           & (pred == 0) & (y == 1)).sum()),
    }])
    summary.to_csv(TABLES_DIR / "q2_error_summary.csv", index=False)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
