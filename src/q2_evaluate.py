"""Q2c - evaluate the tuned models (refit on the full training partition) on validation,
and store out-of-fold (train) and validation predictions for Q4/Q5.

Usage (after src.q2_tune):
    python -m src.q2_evaluate

Selection rule for the "best" Q2 model (used in Q2e): highest mean CV macro-F1 on the
training partition among the non-dummy models (validation scores are not used to pick it).

Outputs
    results/predictions/q2_oof_train.csv           OOF probabilities/predictions (same 5 folds)
    results/predictions/q2_val_predictions.csv     validation probabilities/predictions
    results/tables/q2_oof_metrics.csv
    results/tables/q2_val_metrics.csv
    results/tables/q2_val_per_class.csv
    results/tables/q2_val_confusion_matrices.csv
    results/tables/q2_val_curves.csv               ROC and PR curve points
    results/tables/q2_selection.csv
    results/figures/q2_val_confusion_matrices.png
    results/figures/q2_val_roc_pr.png
    results/models/q2_selection.json
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import cross_val_predict

from src.config import FIGURES_DIR, TABLES_DIR
from src.cv import get_train_folds
from src.data import get_partition, load_splits
from src.metrics import CLASS_NAMES, per_class_table, summary_metrics
from src.plotting import COLORS, style_axes
from src.q2_common import (
    MODEL_LABELS, MODEL_ORDER, MODELS_DIR, N_JOBS, PRED_DIR, load_model,
)

CURVE_COLORS = {"logreg": "#257de0", "naive_bayes": "#f47230", "knn": "#00b894", "dummy": COLORS["muted"]}


def oof_predictions(models, X, y, folds):
    out, times = {}, {}
    for name in MODEL_ORDER:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
            proba = cross_val_predict(clone(models[name]), X, y, cv=folds, method="predict_proba",
                                      n_jobs=N_JOBS)[:, 1]
        times[name] = time.perf_counter() - t0
        out[name] = proba
    return out, times


def plot_confusions(cms):
    fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(4.0 * len(MODEL_ORDER), 3.9))
    for ax, name in zip(axes, MODEL_ORDER):
        cm = cms[name]
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{row_pct[i, j]:.1%}", ha="center", va="center", fontsize=9,
                        color="white" if row_pct[i, j] > 0.6 else COLORS["text"])
        ax.set_xticks([0, 1], [CLASS_NAMES[0], CLASS_NAMES[1]])
        ax.set_yticks([0, 1], [CLASS_NAMES[0], CLASS_NAMES[1]])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(MODEL_LABELS[name], fontsize=10, loc="left")
    fig.suptitle("Q2c validation confusion matrices (count, row %), threshold 0.5", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "q2_val_confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_curves(y, probas, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    curve_rows = []
    for name in MODEL_ORDER:
        p = probas[name]
        fpr, tpr, thr_roc = roc_curve(y, p)
        prec, rec, thr_pr = precision_recall_curve(y, p)
        m = metrics[name]
        ls = "--" if name == "dummy" else "-"
        axes[0].plot(fpr, tpr, color=CURVE_COLORS[name], linewidth=2, linestyle=ls,
                     label=f"{MODEL_LABELS[name]} (AUC {m['roc_auc']:.3f})")
        axes[1].plot(rec, prec, color=CURVE_COLORS[name], linewidth=2, linestyle=ls,
                     label=f"{MODEL_LABELS[name]} (AP {m['pr_auc']:.3f})")
        curve_rows += [{"model": name, "curve": "roc", "x_fpr_or_recall": a, "y_tpr_or_precision": b,
                        "threshold": t} for a, b, t in zip(fpr, tpr, thr_roc)]
        curve_rows += [{"model": name, "curve": "pr", "x_fpr_or_recall": a, "y_tpr_or_precision": b,
                        "threshold": t} for a, b, t in zip(rec, prec, np.append(thr_pr, np.nan))]
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate")
    axes[0].set_title("ROC – validation", loc="left", fontsize=10)
    axes[1].axhline(y.mean(), color=COLORS["muted"], linestyle=":", linewidth=1)
    axes[1].set(xlabel="recall (>50K)", ylabel="precision (>50K)")
    axes[1].set_title(f"Precision–recall – validation (dotted = prevalence {y.mean():.3f})",
                      loc="left", fontsize=10)
    for ax in axes:
        style_axes(ax, grid_axis="both")
        ax.legend(frameon=False, fontsize=8, loc="lower right" if ax is axes[0] else "upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q2_val_roc_pr.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(TABLES_DIR / "q2_val_curves.csv", index=False)


def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr = get_partition("train")
    X_val, y_val = get_partition("val")
    sp = load_splits()
    folds = get_train_folds(y_tr)
    fold_id = np.empty(len(y_tr), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    models = {n: load_model(n) for n in MODEL_ORDER}
    best = pd.read_csv(TABLES_DIR / "q2_best_params.csv").set_index("model")

    oof, oof_times = oof_predictions(models, X_tr, y_tr, folds)
    oof_df = pd.DataFrame({"train_row": np.arange(len(y_tr)), "raw_index": sp["train"],
                           "fold": fold_id, "y_true": y_tr})
    val_df = pd.DataFrame({"val_row": np.arange(len(y_val)), "raw_index": sp["val"], "y_true": y_val})

    oof_rows, val_rows, pc_rows, cm_rows, cms, val_probas, val_metrics = [], [], [], [], {}, {}, {}
    for name in MODEL_ORDER:
        oof_df[f"{name}_proba"] = oof[name]
        oof_df[f"{name}_pred"] = (oof[name] >= 0.5).astype(int)
        oof_rows.append({"model": name, **summary_metrics(y_tr, oof_df[f"{name}_pred"], oof[name]),
                         "oof_wall_time_s": oof_times[name]})

        t0 = time.perf_counter()
        proba = models[name].predict_proba(X_val)[:, 1]
        infer = time.perf_counter() - t0
        pred = (proba >= 0.5).astype(int)  # same decision rule as the OOF predictions
        val_df[f"{name}_proba"] = proba
        val_df[f"{name}_pred"] = pred
        val_probas[name] = proba
        m = summary_metrics(y_val, pred, proba)
        val_metrics[name] = m
        val_rows.append({"model": name, "label": MODEL_LABELS[name],
                         "best_params": best.loc[name, "best_params"],
                         "cv_macro_f1_mean": best.loc[name, "cv_f1_macro_mean"],
                         "cv_macro_f1_std": best.loc[name, "cv_f1_macro_std"],
                         **{f"val_{k}": v for k, v in m.items()},
                         "val_inference_time_s": infer,
                         "tuning_wall_time_s": best.loc[name, "tuning_wall_time_s"]})
        pc = per_class_table(y_val, pred)
        pc.insert(0, "model", name)
        pc_rows.append(pc)
        cm = confusion_matrix(y_val, pred, labels=[0, 1])
        cms[name] = cm
        for i in (0, 1):
            for j in (0, 1):
                cm_rows.append({"model": name, "true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j],
                                "count": int(cm[i, j]), "row_pct": cm[i, j] / cm[i].sum() * 100})

    oof_df.to_csv(PRED_DIR / "q2_oof_train.csv", index=False)
    val_df.to_csv(PRED_DIR / "q2_val_predictions.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(TABLES_DIR / "q2_oof_metrics.csv", index=False)
    val_tab = pd.DataFrame(val_rows)
    val_tab.to_csv(TABLES_DIR / "q2_val_metrics.csv", index=False)
    pd.concat(pc_rows).to_csv(TABLES_DIR / "q2_val_per_class.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(TABLES_DIR / "q2_val_confusion_matrices.csv", index=False)
    plot_confusions(cms)
    plot_curves(y_val, val_probas, val_metrics)

    cand = best.drop(index="dummy")
    chosen = cand["cv_f1_macro_mean"].idxmax()
    sel = pd.DataFrame({"model": cand.index, "cv_macro_f1_mean": cand["cv_f1_macro_mean"].values,
                        "selected": cand.index == chosen})
    sel["rule"] = "highest mean CV macro-F1 on training partition (non-dummy); threshold 0.5"
    sel.to_csv(TABLES_DIR / "q2_selection.csv", index=False)
    (MODELS_DIR / "q2_selection.json").write_text(json.dumps({
        "selected_model": chosen, "rule": sel["rule"].iloc[0], "threshold": 0.5,
        "model_file": f"results/models/q2_{chosen}.joblib"}, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    print(val_tab[["model", "cv_macro_f1_mean", "val_accuracy", "val_macro_f1", "val_roc_auc",
                   "val_pr_auc", "val_fp", "val_fn"]].to_string(index=False))
    print("selected:", chosen)


if __name__ == "__main__":
    main()
