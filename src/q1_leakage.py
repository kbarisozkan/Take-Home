"""Q1d - controlled leakage demonstration on the training partition.

Usage:
    python -m src.q1_leakage

Protocol (identical for every method)
    data      training partition only (validation and test partitions are not touched)
    CV        StratifiedKFold(5, shuffle=True, random_state=SEED); the same fold indices for all
    model     LogisticRegression(max_iter=5000), default C
    selection SelectKBest(f_classif, k=K) before the model in every method
    metrics   ROC-AUC, average precision, accuracy, macro-F1 on each held-out fold

Methods
    V1  VALID        preprocessing + SelectKBest fitted inside each training fold
    A   INVALID      scaling/encoding + SelectKBest fitted once on all CV rows, then CV
    V2  VALID        V1 + in-fold TargetEncoder (cross-fitted) of a high-cardinality key
    B   INVALID      V1 + target mean of the same key computed on all CV rows (held-out labels included)
    C   INVALID      V1 + label proxy (target with 20 % of labels flipped)

Outputs
    results/tables/q1_leakage_cv_folds.csv
    results/tables/q1_leakage_cv_summary.csv
    results/tables/q1_leakage_selected_features.csv
    results/figures/q1_leakage_cv.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from src.config import CV_FOLDS, FIGURES_DIR, SEED, TABLES_DIR
from src.cv import get_train_folds
from src.data import feature_columns, get_partition
from src.plotting import COLORS, style_axes
from src.preprocessing import build_preprocessor, categorical_pipeline, numeric_pipeline

K_BEST = 20
KEY_COLS = ["age", "occupation", "hours-per-week"]
PROXY_FLIP_RATE = 0.20
INVALID_LABEL = "INVALID – demonstration only"
VALID_LABEL = "VALID"
SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
           "accuracy": "accuracy", "f1_macro": "f1_macro"}


def lr():
    return LogisticRegression(max_iter=5000)


def make_key(X):
    """Row-wise concatenation of KEY_COLS (uses features only, no target)."""
    key = None
    for c in KEY_COLS:
        s = X[c].astype(object).where(X[c].notna(), "NA").map(str)
        key = s if key is None else key + "|" + s
    return key


def prep_with_extra(extra_numeric=(), target_encode_key=False):
    num, cat = feature_columns()
    transformers = [("num", numeric_pipeline(True), num + list(extra_numeric)),
                    ("cat", categorical_pipeline(), cat)]
    if target_encode_key:
        transformers.append(("te", Pipeline([
            ("encode", TargetEncoder(target_type="binary",
                                    cv=StratifiedKFold(5, shuffle=True, random_state=SEED))),
        ]), ["key"]))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def selector():
    return ("select", SelectKBest(f_classif, k=K_BEST))


def run():
    X, y = get_partition("train")
    X = X.copy()
    X["key"] = make_key(X)
    folds = get_train_folds(y)  # fixed StratifiedKFold(5, seed 42) folds shared with Q2/Q4/Q5
    key_counts = X["key"].value_counts()

    methods = []

    # V1 VALID
    pipe_v1 = Pipeline([("prep", build_preprocessor(scale=True)), selector(), ("model", lr())])
    methods.append(("V1", VALID_LABEL, "none", "preprocessing + SelectKBest fitted in each training fold",
                    pipe_v1, X))

    # A INVALID: preprocessing + selection on all CV rows
    global_fs = Pipeline([("prep", build_preprocessor(scale=True)), selector()]).fit(X, y)
    X_global = global_fs.transform(X)
    methods.append(("A", INVALID_LABEL, "global preprocessing/selection",
                    "scaling + encoding + SelectKBest fitted on all CV rows before CV",
                    Pipeline([("model", lr())]), X_global))

    # V2 VALID: in-fold cross-fitted target encoding of the key
    pipe_v2 = Pipeline([("prep", prep_with_extra(target_encode_key=True)), selector(), ("model", lr())])
    methods.append(("V2", VALID_LABEL, "none",
                    f"V1 + in-fold TargetEncoder of key ({'×'.join(KEY_COLS)})", pipe_v2, X))

    # B INVALID: target mean of key computed on all CV rows
    X_b = X.copy()
    X_b["key_target_mean_all_rows"] = X_b["key"].map(pd.Series(y, index=X.index).groupby(X["key"]).mean())
    pipe_b = Pipeline([("prep", prep_with_extra(extra_numeric=["key_target_mean_all_rows"])),
                       selector(), ("model", lr())])
    methods.append(("B", INVALID_LABEL, "target-derived feature",
                    f"V1 + target mean of key ({'×'.join(KEY_COLS)}) computed on all CV rows", pipe_b, X_b))

    # C INVALID: noisy copy of the label
    rng = np.random.default_rng(SEED)
    flip = rng.random(len(y)) < PROXY_FLIP_RATE
    X_c = X.copy()
    X_c["label_proxy"] = np.where(flip, 1 - y, y)
    pipe_c = Pipeline([("prep", prep_with_extra(extra_numeric=["label_proxy"])), selector(), ("model", lr())])
    methods.append(("C", INVALID_LABEL, "target-derived feature",
                    f"V1 + label proxy (target with {PROXY_FLIP_RATE:.0%} labels flipped)", pipe_c, X_c))

    fold_rows, estimators = [], {}
    for mid, label, leak, desc, est, data in methods:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            warnings.simplefilter("ignore", category=UserWarning)
            res = cross_validate(est, data, y, cv=folds, scoring=SCORING,
                                 return_estimator=True, n_jobs=1)
        estimators[mid] = res["estimator"]
        for f in range(CV_FOLDS):
            row = {"method_id": mid, "label": label, "leakage_type": leak, "description": desc, "fold": f}
            row.update({m: res[f"test_{m}"][f] for m in SCORING})
            fold_rows.append(row)
    folds_df = pd.DataFrame(fold_rows)

    # summary with paired differences against the matching valid reference
    ref_of = {"V1": "V1", "A": "V1", "V2": "V2", "B": "V2", "C": "V1"}
    summ = []
    for mid, label, leak, desc, _, _ in methods:
        d = folds_df[folds_df["method_id"] == mid].sort_values("fold")
        r = folds_df[folds_df["method_id"] == ref_of[mid]].sort_values("fold")
        row = {"method_id": mid, "label": label, "leakage_type": leak, "description": desc,
               "reference_valid_method": ref_of[mid], "n_folds": CV_FOLDS, "cv_rows": len(y)}
        for m in SCORING:
            row[f"{m}_mean"] = d[m].mean()
            row[f"{m}_std"] = d[m].std(ddof=1)
            row[f"{m}_diff_vs_ref_mean"] = (d[m].to_numpy() - r[m].to_numpy()).mean()
        summ.append(row)
    summary = pd.DataFrame(summ)

    # selected feature sets: global (A) vs per fold (V1)
    names = global_fs.named_steps["prep"].get_feature_names_out()
    global_set = set(names[global_fs.named_steps["select"].get_support()])
    sel_rows = []
    for f, est in enumerate(estimators["V1"]):
        fold_set = set(est.named_steps["prep"].get_feature_names_out()[est.named_steps["select"].get_support()])
        sel_rows.append({"fold": f, "k": K_BEST, "n_common_with_global": len(fold_set & global_set),
                         "only_in_fold": ";".join(sorted(fold_set - global_set)),
                         "only_in_global": ";".join(sorted(global_set - fold_set)),
                         "jaccard_with_global": len(fold_set & global_set) / len(fold_set | global_set)})
    sel_rows.append({"fold": "global", "k": K_BEST, "n_common_with_global": K_BEST,
                     "only_in_fold": "", "only_in_global": ";".join(sorted(global_set)),
                     "jaccard_with_global": 1.0})
    sel_df = pd.DataFrame(sel_rows)

    key_info = {
        "key_columns": "×".join(KEY_COLS), "n_key_levels": len(key_counts),
        "n_singleton_levels": int((key_counts == 1).sum()),
        "pct_rows_in_levels_le_3": float(X["key"].map(key_counts).le(3).mean() * 100),
        "proxy_agreement_with_target": float((X_c["label_proxy"] == y).mean()),
    }
    return folds_df, summary, sel_df, key_info


def plot(folds_df, summary):
    metrics = [("roc_auc", "ROC-AUC"), ("f1_macro", "Macro-F1"), ("accuracy", "Accuracy")]
    order = ["V1", "A", "V2", "B", "C"]
    labels = []
    for mid in order:
        s = summary[summary["method_id"] == mid].iloc[0]
        tag = "VALID" if s["label"] == VALID_LABEL else INVALID_LABEL
        labels.append(f"{mid}  [{tag}]\n{s['description']}")
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5.2), sharey=True)
    ypos = np.arange(len(order))[::-1]
    for ax, (m, title) in zip(axes, metrics):
        for yp, mid in zip(ypos, order):
            d = folds_df[folds_df["method_id"] == mid][m]
            invalid = summary.loc[summary["method_id"] == mid, "label"].iloc[0] != VALID_LABEL
            c = COLORS["invalid"] if invalid else COLORS["valid"]
            ax.scatter(d, np.full(len(d), yp) + np.linspace(-0.12, 0.12, len(d)), s=14, color=c, alpha=0.45,
                       linewidths=0)
            ax.errorbar(d.mean(), yp, xerr=d.std(ddof=1), fmt="D" if invalid else "o", color=c,
                        markersize=8, capsize=4, linewidth=2,
                        markerfacecolor="white" if invalid else c, markeredgewidth=2)
            ax.annotate(f"{d.mean():.4f}", (d.mean(), yp), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color=COLORS["text"])
        v1 = folds_df[folds_df["method_id"] == "V1"][m].mean()
        ax.axvline(v1, color=COLORS["muted"], linestyle=":", linewidth=1)
        ax.set_title(f"{title} (5-fold CV, mean ± SD)", fontsize=10, loc="left")
        style_axes(ax, grid_axis="x")
    axes[0].set_yticks(ypos, labels, fontsize=8)
    for t, mid in zip(axes[0].get_yticklabels(), order):
        if summary.loc[summary["method_id"] == mid, "label"].iloc[0] != VALID_LABEL:
            t.set_color(COLORS["invalid"])
    handles = [plt.Line2D([], [], marker="o", color=COLORS["valid"], linestyle="", markersize=8),
               plt.Line2D([], [], marker="D", color=COLORS["invalid"], markerfacecolor="white",
                          markeredgewidth=2, linestyle="", markersize=8)]
    fig.legend(handles, ["VALID", INVALID_LABEL], loc="upper right", frameon=False, ncol=2)
    fig.suptitle("Q1d leakage demonstration – training partition, identical CV folds; "
                 "dotted line = V1 mean", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIGURES_DIR / "q1_leakage_cv.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    folds_df, summary, sel_df, key_info = run()
    for k, v in key_info.items():
        summary[f"info_{k}"] = v
    folds_df.to_csv(TABLES_DIR / "q1_leakage_cv_folds.csv", index=False)
    summary.to_csv(TABLES_DIR / "q1_leakage_cv_summary.csv", index=False)
    sel_df.to_csv(TABLES_DIR / "q1_leakage_selected_features.csv", index=False)
    plot(folds_df, summary)
    cols = ["method_id", "label", "roc_auc_mean", "roc_auc_std", "f1_macro_mean", "accuracy_mean",
            "roc_auc_diff_vs_ref_mean", "f1_macro_diff_vs_ref_mean"]
    pd.set_option("display.width", 200)
    print(summary[cols].to_string(index=False))
    print(key_info)
    print(sel_df[["fold", "n_common_with_global", "jaccard_with_global"]].to_string(index=False))


if __name__ == "__main__":
    main()
