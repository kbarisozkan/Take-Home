"""Q4d - AdaBoost and Gradient Boosting: macro-F1 against the number of estimators.

Usage (after src.q4_tune):
    python -m src.q4_boosting

For every learning rate of the Q4 grid, one model with the largest n_estimators is fitted on the
full training partition; staged_predict_proba gives training and validation macro-F1 (threshold 0.5)
after every stage. The CV curves (mean over the 5 fixed folds) come from src.q4_tune.

Outputs
    results/tables/q4_boosting_staged_train_val.csv
    results/figures/q4_boosting_staged.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src.config import FIGURES_DIR, TABLES_DIR
from src.data import get_partition
from src.plotting import COLORS, style_axes
from src.preprocessing import build_preprocessor
from src.q4_common import MODEL_LABELS, N_JOBS, THRESHOLD, load_best_params
from src.q4_tune import ADA_GRID, GB_GRID, make_boost

LR_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]


def staged(name, lr, n_max, Xt, y, Xv, yv):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        m = make_boost(name, lr, n_max).fit(Xt, y)
    tr = [f1_score(y, (p[:, 1] >= THRESHOLD).astype(int), average="macro") for p in m.staged_predict_proba(Xt)]
    va = [f1_score(yv, (p[:, 1] >= THRESHOLD).astype(int), average="macro") for p in m.staged_predict_proba(Xv)]
    return pd.DataFrame({"model": name, "learning_rate": lr, "n_estimators": np.arange(1, len(tr) + 1),
                         "train_f1_macro": tr, "val_f1_macro": va})


OSC_RANGE = 0.10   # a curve whose validation macro-F1 still spans more than this over its last half of
                   # stages is drawn in its own panel (first OSC_STAGES stages, linear axis) so it does
                   # not cover the other curves
OSC_STAGES = 60


def unstable(d):
    v = d["val_f1_macro"].to_numpy()
    tail = v[len(v) // 2:]
    return tail.max() - tail.min() > OSC_RANGE


def main(n_jobs=N_JOBS, plot_only=False):
    if plot_only:
        tab = pd.read_csv(TABLES_DIR / "q4_boosting_staged_train_val.csv")
    else:
        X, y = get_partition("train")
        X_val, y_val = get_partition("val")
        prep = build_preprocessor(scale=False).fit(X)
        Xt, Xv = prep.transform(X), prep.transform(X_val)
        jobs = [(n, lr, max(g["n_estimators"])) for n, g in (("adaboost", ADA_GRID), ("gboost", GB_GRID))
                for lr in g["learning_rate"]]
        res = Parallel(n_jobs=n_jobs)(delayed(staged)(n, lr, nm, Xt, y, Xv, y_val) for n, lr, nm in jobs)
        tab = pd.concat(res)
        tab.to_csv(TABLES_DIR / "q4_boosting_staged_train_val.csv", index=False)
    plot(tab)
    last = tab.groupby(["model", "learning_rate"]).tail(1)
    print(last.round(4).to_string(index=False))


def plot(tab):
    cvc = pd.read_csv(TABLES_DIR / "q4_boosting_cv_curves.csv")
    best = load_best_params()["best_params"]
    grids = {"adaboost": ADA_GRID, "gboost": GB_GRID}
    color = {(m, lr): LR_COLORS[j] for m, g in grids.items() for j, lr in enumerate(g["learning_rate"])}
    osc = [(m, lr) for (m, lr), d in tab.groupby(["model", "learning_rate"]) if unstable(d)]
    nrows = 3 if osc else 2
    fig, axes = plt.subplots(nrows, 2, figsize=(15, 4.6 * nrows))
    for row, name in zip(axes, ["adaboost", "gboost"]):
        d = tab[tab["model"] == name]
        c = cvc[cvc["model"] == name]
        for lr in grids[name]["learning_rate"]:
            if (name, lr) in osc:
                continue
            dl, cl = d[np.isclose(d["learning_rate"], lr)], c[np.isclose(c["learning_rate"], lr)]
            row[0].plot(dl["n_estimators"], dl["val_f1_macro"], color=color[name, lr], linewidth=1.8,
                        label=f"lr={lr:g} validation")
            row[0].plot(dl["n_estimators"], dl["train_f1_macro"], color=color[name, lr], linewidth=1.2,
                        linestyle="--", label=f"lr={lr:g} train")
            row[1].plot(cl["n_estimators"], cl["cv_f1_macro_mean"], color=color[name, lr], linewidth=1.8,
                        label=f"lr={lr:g}")
        b = best[name]
        for ax in row:
            ax.axvline(b["n_estimators"], color=COLORS["muted"], linestyle=":", linewidth=1)
            ax.set_xscale("log")
            ax.set_ylabel("macro-F1 (threshold 0.5)")
            ax.set_xlabel("number of estimators (stages), log scale")
            style_axes(ax, grid_axis="both")
        moved = [f"lr={lr:g}" for m, lr in osc if m == name]
        note = f"; {', '.join(moved)} in bottom panels" if moved else ""
        row[0].set_title(f"{MODEL_LABELS[name]} – train (dashed) / validation (solid), refit on full train{note}",
                         loc="left", fontsize=10)
        row[1].set_title(f"{MODEL_LABELS[name]} – CV mean over 5 folds; dotted = selected "
                         f"(lr={b['learning_rate']:g}, n={b['n_estimators']})", loc="left", fontsize=10)
        row[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
        row[1].legend(frameon=False, fontsize=7, loc="lower right")
    if osc:
        for name, lr in osc:
            dl = tab[(tab["model"] == name) & np.isclose(tab["learning_rate"], lr)].iloc[:OSC_STAGES]
            cl = cvc[(cvc["model"] == name) & np.isclose(cvc["learning_rate"], lr)].iloc[:OSC_STAGES]
            axes[2, 0].plot(dl["n_estimators"], dl["val_f1_macro"], color=color[name, lr], linewidth=1.8,
                            marker="o", markersize=3, label=f"{MODEL_LABELS[name]} lr={lr:g} validation")
            axes[2, 0].plot(dl["n_estimators"], dl["train_f1_macro"], color=color[name, lr], linewidth=1.2,
                            linestyle="--", label=f"{MODEL_LABELS[name]} lr={lr:g} train")
            axes[2, 1].plot(cl["n_estimators"], cl["cv_f1_macro_mean"], color=color[name, lr], linewidth=1.8,
                            marker="o", markersize=3, label=f"{MODEL_LABELS[name]} lr={lr:g}")
        lab = ", ".join(f"{MODEL_LABELS[m]} lr={lr:g}" for m, lr in osc)
        axes[2, 0].set_title(f"{lab} – train/validation, first {OSC_STAGES} stages\n(validation range "
                             f"> {OSC_RANGE:g} over the last half of stages; all stages in the table)",
                             loc="left", fontsize=10)
        axes[2, 1].set_title(f"{lab} – CV mean over 5 folds, first {OSC_STAGES} stages", loc="left",
                             fontsize=10)
        for ax in axes[2]:
            ax.set_xlabel("number of estimators (stages), linear scale")
            ax.set_ylabel("macro-F1 (threshold 0.5)")
            style_axes(ax, grid_axis="both")
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.35 * (hi - lo))  # room for the legend above the curves
            ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle("Q4d boosting: macro-F1 vs number of estimators (staged_predict_proba)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIGURES_DIR / "q4_boosting_staged.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=N_JOBS, help="worker processes (lower it if memory is short)")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the stored table")
    a = ap.parse_args()
    main(a.n_jobs, a.plot_only)
