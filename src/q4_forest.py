"""Q4c - Random Forest: one-at-a-time sweeps of n_estimators, max_depth and max_features.

Usage (after src.q4_tune):
    python -m src.q4_forest

Each sweep changes one parameter and keeps the others at the CV-selected values (q4_best_params.json).
Models are fitted on the full training partition (unscaled preprocessing fitted on the same rows)
and scored on training rows, out-of-bag rows (OOB) and validation, all with threshold 0.5.
For every max_features value: mean pairwise Pearson correlation between the trees' validation
P(>50K) vectors, and mean single-tree vs ensemble validation macro-F1.

Outputs
    results/tables/q4_forest_sweeps.csv
    results/tables/q4_forest_tree_correlation.csv
    results/figures/q4_forest_sweeps.png
    results/figures/q4_forest_tree_correlation.png
"""
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.data import get_partition
from src.plotting import COLORS, style_axes
from src.preprocessing import build_preprocessor
from src.q4_common import N_JOBS, THRESHOLD, load_best_params
from src.q4_tune import FOREST_N_ESTIMATORS

N_ESTIMATORS = [10, 25, 50, 100, 200, 400]
MAX_DEPTH = [2, 4, 6, 8, 10, 12, 16, 20, None]
MAX_FEATURES = [1, 3, "sqrt", 18, 36, 64, None]


def f1(y, p):
    return f1_score(y, (p >= THRESHOLD).astype(int), average="macro", zero_division=0)


def scores(rf, Xt, y, Xv, yv):
    dec = rf.oob_decision_function_
    # rows that were in-bag for every tree have no OOB vote: NaN in older and [0, 0] in recent sklearn
    ok = ~np.isnan(dec).any(axis=1) & (dec.sum(axis=1) > 0)
    oob = dec[:, 1]
    return {"train_f1_macro": f1(y, rf.predict_proba(Xt)[:, 1]),
            "oob_f1_macro": f1(y[ok], oob[ok]),
            "oob_accuracy": accuracy_score(y[ok], (oob[ok] >= THRESHOLD).astype(int)),
            "oob_rows_used": int(ok.sum()),
            "val_f1_macro": f1(yv, rf.predict_proba(Xv)[:, 1])}


def mf_label(v, n_feat):
    if v is None:
        return f"None ({n_feat})"
    if v == "sqrt":
        return f"sqrt ({int(np.sqrt(n_feat))})"
    return str(v)


def tree_stats(rf, Xv, yv):
    P = np.vstack([t.predict_proba(Xv)[:, 1] for t in rf.estimators_])
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(P)
    iu = np.triu_indices(len(P), k=1)
    pair = C[iu]
    single = np.array([f1(yv, p) for p in P])
    return {"mean_pairwise_corr": float(np.nanmean(pair)), "median_pairwise_corr": float(np.nanmedian(pair)),
            "n_pairs": int(np.isfinite(pair).sum()),
            "mean_single_tree_val_f1": single.mean(), "std_single_tree_val_f1": single.std(),
            "ensemble_val_f1": f1(yv, rf.predict_proba(Xv)[:, 1])}


def main():
    best = load_best_params()["best_params"]["forest"]
    X, y = get_partition("train")
    X_val, y_val = get_partition("val")
    prep = build_preprocessor(scale=False).fit(X)
    Xt, Xv = prep.transform(X), prep.transform(X_val)
    n_feat = Xt.shape[1]
    base = dict(n_estimators=FOREST_N_ESTIMATORS, max_depth=best["max_depth"], max_features=best["max_features"],
                min_samples_leaf=best["min_samples_leaf"], oob_score=True, random_state=SEED, n_jobs=N_JOBS)
    rows, corr_rows = [], []

    rf = RandomForestClassifier(**{**base, "n_estimators": N_ESTIMATORS[0]}, warm_start=True)
    for n in N_ESTIMATORS:
        rf.set_params(n_estimators=n)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OOB warning for very small forests
            rf.fit(Xt, y)
        rows.append({"sweep": "n_estimators", "value": str(n), "x": n, **scores(rf, Xt, y, Xv, y_val),
                     "incremental_fit_time_s": time.perf_counter() - t0})
        print("n_estimators", n, rows[-1]["val_f1_macro"])

    for d in MAX_DEPTH:
        t0 = time.perf_counter()
        rf = RandomForestClassifier(**{**base, "max_depth": d}).fit(Xt, y)
        rows.append({"sweep": "max_depth", "value": str(d), "x": d if d is not None else 60,
                     **scores(rf, Xt, y, Xv, y_val), "fit_time_s": time.perf_counter() - t0,
                     "mean_tree_depth": float(np.mean([t.get_depth() for t in rf.estimators_]))})
        print("max_depth", d, rows[-1]["val_f1_macro"])

    for j, mf in enumerate(MAX_FEATURES):
        t0 = time.perf_counter()
        rf = RandomForestClassifier(**{**base, "max_features": mf}).fit(Xt, y)
        fit_t = time.perf_counter() - t0
        lab = mf_label(mf, n_feat)
        rows.append({"sweep": "max_features", "value": lab, "x": j, **scores(rf, Xt, y, Xv, y_val),
                     "fit_time_s": fit_t})
        corr_rows.append({"max_features": lab, "features_per_split": rf.estimators_[0].max_features_,
                          "n_trees": len(rf.estimators_), **tree_stats(rf, Xv, y_val),
                          "oob_f1_macro": rows[-1]["oob_f1_macro"], "fit_time_s": fit_t})
        print("max_features", lab, corr_rows[-1]["mean_pairwise_corr"], corr_rows[-1]["ensemble_val_f1"])

    sweeps = pd.DataFrame(rows)
    sweeps.insert(1, "fixed_params", str({k: v for k, v in base.items() if k in
                                           ("n_estimators", "max_depth", "max_features", "min_samples_leaf")}))
    sweeps.to_csv(TABLES_DIR / "q4_forest_sweeps.csv", index=False)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(TABLES_DIR / "q4_forest_tree_correlation.csv", index=False)
    plot_sweeps(sweeps, base)
    plot_corr(corr)
    print(corr.round(4).to_string(index=False))


def plot_sweeps(sweeps, base):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), sharey=True)
    for ax, sw in zip(axes, ["n_estimators", "max_depth", "max_features"]):
        d = sweeps[sweeps["sweep"] == sw]
        x = np.arange(len(d))
        for col, c, lab in (("train_f1_macro", COLORS["valid"], "train"), ("oob_f1_macro", "#00b894", "OOB"),
                            ("val_f1_macro", COLORS["alt"], "validation")):
            ax.plot(x, d[col], marker="o", color=c, linewidth=2, label=lab)
        ax.set_xticks(x, d["value"], rotation=0 if sw != "max_features" else 20, fontsize=8)
        ax.set(xlabel=sw, ylabel="macro-F1 (threshold 0.5)")
        ax.set_title(f"Random Forest – {sw}", loc="left", fontsize=10)
        style_axes(ax, grid_axis="both")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Q4c one-at-a-time sweeps; other parameters fixed at the CV-selected values "
                 f"(n_estimators={base['n_estimators']}, max_depth={base['max_depth']}, "
                 f"max_features={base['max_features']}, min_samples_leaf={base['min_samples_leaf']})",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "q4_forest_sweeps.png", dpi=200)
    plt.close(fig)


def plot_corr(corr):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    x = np.arange(len(corr))
    axes[0].plot(x, corr["mean_pairwise_corr"], marker="o", color=COLORS["valid"], linewidth=2)
    axes[0].set(xlabel="max_features (features tried per split)", ylabel="mean pairwise correlation")
    axes[0].set_title("Correlation between trees' validation P(>50K)", loc="left", fontsize=10)
    axes[1].plot(x, corr["ensemble_val_f1"], marker="o", color=COLORS["alt"], linewidth=2, label="ensemble")
    axes[1].errorbar(x, corr["mean_single_tree_val_f1"], yerr=corr["std_single_tree_val_f1"], marker="s",
                     color="#00b894", linewidth=2, capsize=3, label="single tree (mean ± SD)")
    axes[1].set(xlabel="max_features (features tried per split)", ylabel="validation macro-F1")
    axes[1].set_title("Single trees vs ensemble – validation", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, corr["max_features"], fontsize=8)
        style_axes(ax, grid_axis="both")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q4_forest_tree_correlation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
