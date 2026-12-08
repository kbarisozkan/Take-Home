"""Q5a - fold-level cross-validation scores of all frozen candidates (no refitting).

Usage:
    python -m src.q5_cv

Fold scores are computed from the stored out-of-fold probabilities (fixed folds in
data/cv_folds_train.json, threshold 0.5). Their means are checked against the CV means stored by
the Q2/Q4 tuning (identical folds and models, so they must agree).

Outputs
    results/tables/q5_cv_fold_scores.csv     one row per model x fold
    results/tables/q5_cv_summary.csv         mean, SD (ddof=0 as GridSearchCV, and ddof=1), min, max
    results/figures/q5_cv_boxplot.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import FIGURES_DIR, TABLES_DIR
from src.plotting import COLORS, style_axes
from src.q5_common import CANDIDATES, MODEL_COLORS, MODEL_LABELS, SOURCE, load_predictions

METRICS = {"macro_f1": lambda y, p: f1_score(y, p, average="macro", zero_division=0),
           "accuracy": accuracy_score}


def tuning_cv_means():
    q2 = pd.read_csv(TABLES_DIR / "q2_best_params.csv").set_index("model")
    q4 = pd.read_csv(TABLES_DIR / "q4_best_params.csv").set_index("model")
    out = {}
    for m in CANDIDATES:
        t = q2 if SOURCE[m] == "q2" else q4
        out[m] = {"macro_f1": t.loc[m, "cv_f1_macro_mean"], "accuracy": t.loc[m, "cv_accuracy_mean"]}
    return out


def main():
    oof = load_predictions("oof")
    y, fold = oof["y_true"].to_numpy(), oof["fold"].to_numpy()
    rows = []
    for m in CANDIDATES:
        pred = oof[f"{m}_pred"].to_numpy()
        for k in np.unique(fold):
            sel = fold == k
            rows.append({"model": m, "label": MODEL_LABELS[m], "fold": int(k), "n_val_fold": int(sel.sum()),
                         **{name: f(y[sel], pred[sel]) for name, f in METRICS.items()}})
    folds = pd.DataFrame(rows)
    folds.to_csv(TABLES_DIR / "q5_cv_fold_scores.csv", index=False)

    ref = tuning_cv_means()
    summ = []
    for m in CANDIDATES:
        d = folds[folds["model"] == m]
        r = {"model": m, "label": MODEL_LABELS[m], "source": SOURCE[m].upper(), "n_folds": len(d)}
        for name in METRICS:
            v = d[name].to_numpy()
            r |= {f"cv_{name}_mean": v.mean(), f"cv_{name}_sd": v.std(ddof=0), f"cv_{name}_sd_ddof1": v.std(ddof=1),
                  f"cv_{name}_min": v.min(), f"cv_{name}_max": v.max(),
                  f"abs_diff_vs_tuning_{name}": abs(v.mean() - ref[m][name])}
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(TABLES_DIR / "q5_cv_summary.csv", index=False)
    worst = summ[[c for c in summ if c.startswith("abs_diff")]].to_numpy().max()
    if worst > 1e-9:
        raise RuntimeError(f"fold means differ from the tuning CV means (max abs diff {worst})")
    plot(folds, summ)
    pd.set_option("display.width", 200)
    print(summ[["model", "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd"]]
          .round(4).to_string(index=False))
    print(f"max |fold mean - tuning CV mean| = {worst:.2e}")


def plot(folds, summ):
    shown = [m for m in summ.sort_values("cv_macro_f1_mean")["model"] if m != "dummy"]
    dummy = summ.set_index("model").loc["dummy"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    rng = np.random.default_rng(0)  # jitter of the plotted fold points only
    for ax, name, lab in zip(axes, METRICS, ("macro-F1", "accuracy")):
        data = [folds.loc[folds["model"] == m, name].to_numpy() for m in shown]
        ax.boxplot(data, orientation="horizontal", widths=0.5, showfliers=False,
                   medianprops={"color": COLORS["text"], "linewidth": 1.5},
                   boxprops={"color": COLORS["muted"]}, whiskerprops={"color": COLORS["muted"]},
                   capprops={"color": COLORS["muted"]})
        for i, (m, v) in enumerate(zip(shown, data), start=1):
            ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), color=MODEL_COLORS[m], s=28, zorder=3,
                       edgecolors="white", linewidths=0.6)
            ax.scatter(v.mean(), i, marker="|", s=250, color=MODEL_COLORS[m], zorder=4, linewidths=2.5)
        ax.set_yticks(range(1, len(shown) + 1), [MODEL_LABELS[m] for m in shown], fontsize=9)
        ax.set_xlabel(f"{lab} per fold (threshold 0.5)")
        ax.set_title(f"CV {lab}: 5 fixed folds (box = quartiles, dots = folds, bar = mean)\n"
                     f"Dummy reference off scale: {dummy[f'cv_{name}_mean']:.3f} ± {dummy[f'cv_{name}_sd']:.4f}",
                     loc="left", fontsize=9.5)
        style_axes(ax, grid_axis="x")
    fig.suptitle("Q5a cross-validation scores of the frozen candidates (out-of-fold predictions)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES_DIR / "q5_cv_boxplot.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
