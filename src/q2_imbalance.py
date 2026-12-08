"""Q2d - class-imbalance interventions on the tuned Q2 models.

Usage (after src.q2_evaluate):
    python -m src.q2_imbalance

Variants (hyperparameters otherwise fixed at the Q2b optimum)
    baseline           no intervention, threshold 0.5 (logreg: class_weight=None)
    class_weight       logreg only: class_weight="balanced", threshold 0.5
    oversampling       random oversampling of the minority class inside the training data only
                       (each CV training fold for OOF; the full training partition for validation)
    threshold          baseline probabilities; threshold maximising OOF macro-F1 on the training
                       partition, then applied unchanged to validation

Every variant is scored out-of-fold on the training partition (same 5 folds) and on validation
after refitting on the full training partition.

Outputs
    results/tables/q2_imbalance_summary.csv
    results/tables/q2_imbalance_classwise.csv
    results/tables/q2_thresholds.csv
    results/tables/q2_threshold_curves.csv
    results/figures/q2_threshold_curves.png
    results/figures/q2_imbalance_classwise.png
    results/predictions/q2_imbalance_oof_train.csv
    results/predictions/q2_imbalance_val_predictions.csv
    results/models/q2_logreg_balanced.joblib, q2_<model>_oversampled.joblib
    results/models/q2_thresholds.json
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.cv import get_train_folds
from src.data import get_partition
from src.imbalance import RandomOverSampledClassifier
from src.metrics import best_threshold, per_class_table, summary_metrics
from src.plotting import COLORS, style_axes
from src.q2_common import MODEL_LABELS, MODELS_DIR, N_JOBS, PRED_DIR, load_model

MODELS = ["logreg", "naive_bayes", "knn"]
VARIANT_ORDER = ["baseline", "class_weight", "oversampling", "threshold"]
VARIANT_LABELS = {"baseline": "baseline (t=0.5)", "class_weight": "class_weight=balanced (t=0.5)",
                  "oversampling": "random oversampling, train folds only (t=0.5)",
                  "threshold": "OOF-tuned threshold"}
VARIANT_COLORS = {"baseline": "#257de0", "class_weight": "#f47230", "oversampling": "#00b894",
                  "threshold": "#f2a600"}


def fit_variant(est, X_tr, y_tr, X_val, folds):
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
        oof = cross_val_predict(clone(est), X_tr, y_tr, cv=folds, method="predict_proba",
                                n_jobs=N_JOBS)[:, 1]
        fitted = clone(est).fit(X_tr, y_tr)
    val = fitted.predict_proba(X_val)[:, 1]
    return oof, val, fitted, time.perf_counter() - t0


def main():
    X_tr, y_tr = get_partition("train")
    X_val, y_val = get_partition("val")
    folds = get_train_folds(y_tr)
    oof_base = pd.read_csv(PRED_DIR / "q2_oof_train.csv")
    val_base = pd.read_csv(PRED_DIR / "q2_val_predictions.csv")
    assert (oof_base["y_true"].to_numpy() == y_tr).all() and (val_base["y_true"].to_numpy() == y_val).all()

    probs = {}   # (model, variant) -> (oof_proba, val_proba, threshold, time)
    thr_rows, curve_rows, thr_json = [], [], {}
    for name in MODELS:
        base = load_model(name)
        if name == "logreg":
            base = clone(base).set_params(model__class_weight=None)
        p_oof, p_val = oof_base[f"{name}_proba"].to_numpy(), val_base[f"{name}_proba"].to_numpy()
        if name == "logreg" and load_model(name).get_params()["model__class_weight"] is not None:
            p_oof, p_val, _, _ = fit_variant(base, X_tr, y_tr, X_val, folds)
        probs[(name, "baseline")] = (p_oof, p_val, 0.5, np.nan)

        if name == "logreg":
            est = clone(base).set_params(model__class_weight="balanced")
            o, v, fitted, t = fit_variant(est, X_tr, y_tr, X_val, folds)
            probs[(name, "class_weight")] = (o, v, 0.5, t)
            joblib.dump(fitted, MODELS_DIR / "q2_logreg_balanced.joblib")

        est = RandomOverSampledClassifier(clone(base), random_state=SEED)
        o, v, fitted, t = fit_variant(est, X_tr, y_tr, X_val, folds)
        probs[(name, "oversampling")] = (o, v, 0.5, t)
        joblib.dump(fitted, MODELS_DIR / f"q2_{name}_oversampled.joblib")

        t_star, curve = best_threshold(y_tr, p_oof)
        probs[(name, "threshold")] = (p_oof, p_val, t_star, 0.0)
        curve.insert(0, "model", name)
        curve_rows.append(curve)
        thr_rows.append({"model": name, "threshold_source": "OOF probabilities, training partition",
                         "selected_threshold": t_star,
                         "oof_macro_f1_at_selected": curve.loc[np.isclose(curve["threshold"], t_star),
                                                               "macro_f1"].iloc[0],
                         "oof_macro_f1_at_0.5": curve.loc[np.isclose(curve["threshold"], 0.5),
                                                          "macro_f1"].iloc[0]})
        thr_json[name] = t_star
        print(f"{name}: threshold {t_star:.2f}")

    summary, classwise = [], []
    oof_out = pd.DataFrame({"raw_index": oof_base["raw_index"], "fold": oof_base["fold"], "y_true": y_tr})
    val_out = pd.DataFrame({"raw_index": val_base["raw_index"], "y_true": y_val})
    for (name, var), (p_oof, p_val, t, fit_t) in probs.items():
        for split, y, p in (("oof_train", y_tr, p_oof), ("validation", y_val, p_val)):
            pred = (p >= t).astype(int)
            summary.append({"model": name, "variant": var, "variant_label": VARIANT_LABELS[var],
                            "split": split, "threshold": t, **summary_metrics(y, pred, p),
                            "pred_positive_rate": pred.mean(), "true_positive_rate_prevalence": y.mean(),
                            "extra_fit_time_s": fit_t})
            pc = per_class_table(y, pred)
            pc.insert(0, "split", split)
            pc.insert(0, "variant", var)
            pc.insert(0, "model", name)
            classwise.append(pc)
        if var != "threshold":
            oof_out[f"{name}__{var}_proba"] = p_oof
            val_out[f"{name}__{var}_proba"] = p_val
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES_DIR / "q2_imbalance_summary.csv", index=False)
    classwise = pd.concat(classwise)
    classwise.to_csv(TABLES_DIR / "q2_imbalance_classwise.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(TABLES_DIR / "q2_thresholds.csv", index=False)
    curves = pd.concat(curve_rows)
    curves.to_csv(TABLES_DIR / "q2_threshold_curves.csv", index=False)
    oof_out.to_csv(PRED_DIR / "q2_imbalance_oof_train.csv", index=False)
    val_out.to_csv(PRED_DIR / "q2_imbalance_val_predictions.csv", index=False)
    (MODELS_DIR / "q2_thresholds.json").write_text(json.dumps(
        {"source": "argmax OOF macro-F1 on training partition, grid 0.05..0.95 step 0.01",
         "thresholds": thr_json}, indent=2), encoding="utf-8")

    plot_thresholds(curves, thr_json)
    plot_classwise(classwise)
    pd.set_option("display.width", 220)
    v = summary[summary["split"] == "validation"]
    print(v[["model", "variant", "threshold", "accuracy", "macro_f1", "balanced_accuracy", "fp", "fn",
             "fpr", "fnr"]].to_string(index=False))


LABEL_OFFSETS = {"logreg": (-18, 8), "knn": (16, -14), "naive_bayes": (0, 8)}


def plot_thresholds(curves, thr):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    colors = {"logreg": "#257de0", "naive_bayes": "#f47230", "knn": "#00b894"}
    for name in MODELS:
        d = curves[curves["model"] == name]
        ax.plot(d["threshold"], d["macro_f1"], color=colors[name], linewidth=2, label=MODEL_LABELS[name])
        best = d.loc[np.isclose(d["threshold"], thr[name])]
        ax.scatter(best["threshold"], best["macro_f1"], color=colors[name], s=50, zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"t={thr[name]:.2f}", (best["threshold"].iloc[0], best["macro_f1"].iloc[0]),
                    xytext=LABEL_OFFSETS[name], textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(0.5, color=COLORS["muted"], linestyle=":", linewidth=1)
    ax.set(xlabel="decision threshold on P(>50K)", ylabel="OOF macro-F1 (training partition)")
    ax.set_title("Q2d threshold selection on out-of-fold probabilities", loc="left", fontsize=10)
    style_axes(ax, grid_axis="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q2_threshold_curves.png", dpi=200)
    plt.close(fig)


def plot_classwise(classwise):
    d = classwise[classwise["split"] == "validation"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.2 * len(MODELS), 4.3), sharey=True)
    for ax, name in zip(axes, MODELS):
        dm = d[d["model"] == name]
        variants = [v for v in VARIANT_ORDER if v in set(dm["variant"])]
        width = 0.8 / len(variants)
        for j, var in enumerate(variants):
            dv = dm[dm["variant"] == var].set_index("class").loc[["<=50K", ">50K"]]
            x = np.arange(2) + (j - (len(variants) - 1) / 2) * width
            ax.bar(x, dv["recall"], width=width * 0.92, color=VARIANT_COLORS[var], label=VARIANT_LABELS[var])
            for xi, r in zip(x, dv["recall"]):
                ax.text(xi, r + 0.01, f"{r:.2f}", ha="center", fontsize=7, color=COLORS["text"])
        ax.set_xticks([0, 1], ["<=50K", ">50K"])
        ax.set_ylim(0, 1.08)
        ax.set_title(MODEL_LABELS[name], loc="left", fontsize=10)
        ax.set_ylabel("validation recall (1 − class error rate)")
        style_axes(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=VARIANT_COLORS[v]) for v in VARIANT_ORDER]
    fig.legend(handles, [VARIANT_LABELS[v] for v in VARIANT_ORDER], loc="lower center", ncol=4,
               frameon=False, fontsize=8)
    fig.suptitle("Q2d class-wise recall on validation per imbalance intervention", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(FIGURES_DIR / "q2_imbalance_classwise.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
