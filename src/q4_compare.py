"""Q4e - comparison of the finalized tree models and the frozen Q2 Logistic Regression, feature
importance, and stored predictions for Q5.

Usage (after src.q4_tune):
    python -m src.q4_compare

Comparison (threshold 0.5): CV macro-F1/accuracy (mean, SD over the fixed 5 folds, from tuning),
pooled OOF metrics, validation metrics, training time (refit of a clone on the full training
partition, single core: n_jobs=1) and validation inference time (median of 3 runs).

Importance
    impurity     feature_importances_ of the tree models; one-hot columns summed back to their raw column
    permutation  sklearn permutation_importance on validation, raw columns permuted, macro-F1 at 0.5,
                 n_repeats=10, random_state=42 (all five models, including Logistic Regression)
    grouped      relationship + sex + marital-status permuted jointly (same row permutation), 10 repeats

Outputs
    results/tables/q4_model_comparison.csv
    results/tables/q4_feature_importance.csv, q4_impurity_importance_onehot.csv,
    q4_importance_rank_agreement.csv, q4_grouped_permutation.csv
    results/tables/q4_categorical_association.csv, q4_crosstabs.csv
    results/figures/q4_feature_importance.png, q4_model_comparison.png
    results/predictions/q4_oof_train.csv, q4_val_predictions.csv
"""
import copy
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.cv import get_train_folds
from src.data import feature_columns, get_partition, load_raw, load_splits
from src.metrics import f1_at_threshold, summary_metrics
from src.plotting import COLORS, style_axes
from src.q4_common import (
    ALL_MODELS, MODEL_COLORS, MODEL_LABELS, N_JOBS, PRED_DIR, THRESHOLD, TREE_MODELS, load_model,
    original_column_map,
)

GROUP = ["relationship", "sex", "marital-status"]
N_REPEATS = 10


def single_core(est, fitted=False):
    """Copy of a pipeline whose model uses one core (clone = unfitted; deepcopy keeps the fit)."""
    est = copy.deepcopy(est) if fitted else clone(est)
    if "n_jobs" in est.named_steps["model"].get_params():
        est.set_params(model__n_jobs=1)
    return est


def fold_f1(y, pred, fold_id):
    from sklearn.metrics import f1_score
    return np.array([f1_score(y[fold_id == k], pred[fold_id == k], average="macro")
                     for k in np.unique(fold_id)])


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))), ct


def main(n_jobs=N_JOBS):
    for d in (TABLES_DIR, FIGURES_DIR, PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    X, y = get_partition("train")
    X_val, y_val = get_partition("val")
    folds = get_train_folds(y)
    sp = load_splits()
    models = {m: load_model(m) for m in ALL_MODELS}
    q4b = pd.read_csv(TABLES_DIR / "q4_best_params.csv").set_index("model")
    q2b = pd.read_csv(TABLES_DIR / "q2_best_params.csv").set_index("model")
    q2_oof = pd.read_csv(PRED_DIR / "q2_oof_train.csv")
    q2_val = pd.read_csv(PRED_DIR / "q2_val_predictions.csv")

    fold_id = np.empty(len(y), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    oof_df = pd.DataFrame({"train_row": np.arange(len(y)), "raw_index": sp["train"], "fold": fold_id, "y_true": y})
    val_df = pd.DataFrame({"val_row": np.arange(len(y_val)), "raw_index": sp["val"], "y_true": y_val})

    rows = []
    for m in ALL_MODELS:
        est = models[m]
        if m == "logreg":
            oof = q2_oof["logreg_proba"].to_numpy()
            params = q2b.loc["logreg", "best_params"]
            cv = {k: q2b.loc["logreg", f"cv_{k}"] for k in ("f1_macro_mean", "f1_macro_std",
                                                          "accuracy_mean", "accuracy_std")}
        else:
            oof = cross_val_predict(single_core(est), X, y, cv=folds, method="predict_proba",
                                    n_jobs=n_jobs)[:, 1]
            params = q4b.loc[m, "best_params"]
            cv = {k: q4b.loc[m, f"cv_{k}"] for k in ("f1_macro_mean", "f1_macro_std", "accuracy_mean",
                                                   "accuracy_std")}
        t0 = time.perf_counter()
        single_core(est).fit(X, y)
        train_t = time.perf_counter() - t0
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            p_val = est.predict_proba(X_val)[:, 1]
            times.append(time.perf_counter() - t0)
        oof_df[f"{m}_proba"], oof_df[f"{m}_pred"] = oof, (oof >= THRESHOLD).astype(int)
        val_df[f"{m}_proba"], val_df[f"{m}_pred"] = p_val, (p_val >= THRESHOLD).astype(int)
        oo = summary_metrics(y, (oof >= THRESHOLD).astype(int), oof)
        va = summary_metrics(y_val, (p_val >= THRESHOLD).astype(int), p_val)
        rows.append({"model": m, "label": MODEL_LABELS[m], "params": params,
                     "cv_macro_f1_mean": cv["f1_macro_mean"], "cv_macro_f1_std": cv["f1_macro_std"],
                     "cv_accuracy_mean": cv["accuracy_mean"], "cv_accuracy_std": cv["accuracy_std"],
                     "oof_macro_f1": oo["macro_f1"], "oof_accuracy": oo["accuracy"],
                     **{f"val_{k}": v for k, v in va.items()},
                     "train_time_s_single_core": train_t, "val_inference_time_s": float(np.median(times)),
                     "val_inference_ms_per_1k_rows": float(np.median(times)) / len(y_val) * 1e6})
        print(f"{m:9s} CV {cv['f1_macro_mean']:.4f}  val {va['macro_f1']:.4f}  train {train_t:.1f}s")
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLES_DIR / "q4_model_comparison.csv", index=False)
    oof_df.to_csv(PRED_DIR / "q4_oof_train.csv", index=False)
    val_df.to_csv(PRED_DIR / "q4_val_predictions.csv", index=False)
    prediction_checks(comp, oof_df, val_df, q2_oof, q2_val, sp, y, y_val, fold_id)
    plot_comparison(comp)

    # impurity importance (aggregated to raw columns)
    num, cat = feature_columns()
    raw_cols = num + cat
    imp_rows, onehot_rows = [], []
    for m in TREE_MODELS:
        prep, model = models[m].named_steps["prep"], models[m].named_steps["model"]
        raw, names = original_column_map(prep)
        fi = model.feature_importances_
        for n, r, v in zip(names, raw, fi):
            onehot_rows.append({"model": m, "encoded_feature": n, "raw_column": r, "impurity_importance": v})
        agg = pd.Series(fi, index=raw).groupby(level=0).sum()
        for c in raw_cols:
            imp_rows.append({"model": m, "feature": c, "impurity_importance": agg.get(c, 0.0)})
    imp = pd.DataFrame(imp_rows)
    pd.DataFrame(onehot_rows).sort_values(["model", "impurity_importance"], ascending=[True, False]).to_csv(
        TABLES_DIR / "q4_impurity_importance_onehot.csv", index=False)

    # permutation importance on validation (raw columns)
    perm_rows, group_rows = [], []
    for m in ALL_MODELS:
        r = permutation_importance(single_core(models[m], fitted=True), X_val, y_val, scoring=f1_at_threshold,
                                   n_repeats=N_REPEATS, random_state=SEED, n_jobs=n_jobs)
        for c, mu, sd in zip(X_val.columns, r.importances_mean, r.importances_std):
            perm_rows.append({"model": m, "feature": c, "perm_importance_mean": mu, "perm_importance_std": sd})
        base = f1_at_threshold(models[m], X_val, y_val)
        rng = np.random.RandomState(SEED)
        drops = []
        for _ in range(N_REPEATS):
            idx = rng.permutation(len(X_val))
            Xp = X_val.copy()
            Xp[GROUP] = X_val[GROUP].to_numpy()[idx]
            drops.append(base - f1_at_threshold(models[m], Xp, y_val))
        indiv = {c: r.importances_mean[list(X_val.columns).index(c)] for c in GROUP}
        group_rows.append({"model": m, "group": "+".join(GROUP), "baseline_val_f1": base,
                           "joint_drop_mean": np.mean(drops), "joint_drop_std": np.std(drops),
                           **{f"single_drop_{c}": v for c, v in indiv.items()},
                           "sum_of_single_drops": sum(indiv.values())})
    perm = pd.DataFrame(perm_rows)
    fi_tab = perm.merge(imp, on=["model", "feature"], how="left")
    fi_tab["impurity_rank"] = fi_tab.groupby("model")["impurity_importance"].rank(ascending=False)
    fi_tab["perm_rank"] = fi_tab.groupby("model")["perm_importance_mean"].rank(ascending=False)
    fi_tab.to_csv(TABLES_DIR / "q4_feature_importance.csv", index=False)
    pd.DataFrame(group_rows).to_csv(TABLES_DIR / "q4_grouped_permutation.csv", index=False)
    agree = []
    for m in TREE_MODELS:
        d = fi_tab[fi_tab["model"] == m]
        rho, p = spearmanr(d["impurity_importance"], d["perm_importance_mean"])
        top_imp = d.nsmallest(3, "impurity_rank")["feature"].tolist()
        top_perm = d.nsmallest(3, "perm_rank")["feature"].tolist()
        agree.append({"model": m, "spearman_rho_impurity_vs_permutation": rho, "p_value": p,
                      "top3_impurity": ";".join(top_imp), "top3_permutation": ";".join(top_perm)})
    pd.DataFrame(agree).to_csv(TABLES_DIR / "q4_importance_rank_agreement.csv", index=False)
    plot_importance(fi_tab)

    # association among relationship, sex, marital-status (training partition)
    raw_tr = load_raw().iloc[sp["train"]].reset_index(drop=True)
    assoc, cts = [], []
    for i, a in enumerate(GROUP):
        for b in GROUP[i + 1:]:
            v, ct = cramers_v(raw_tr[a], raw_tr[b])
            assoc.append({"variable_1": a, "variable_2": b, "cramers_v_train": v, "n": int(ct.values.sum())})
            long = ct.stack().reset_index()
            long.columns = ["level_1", "level_2", "count"]
            long.insert(0, "pair", f"{a} x {b}")
            cts.append(long)
    ytr = (raw_tr["class"] == ">50K").astype(int)
    for a in GROUP:
        v, _ = cramers_v(raw_tr[a], ytr)
        assoc.append({"variable_1": a, "variable_2": "target (>50K)", "cramers_v_train": v, "n": len(ytr)})
    pd.DataFrame(assoc).to_csv(TABLES_DIR / "q4_categorical_association.csv", index=False)
    pd.concat(cts).to_csv(TABLES_DIR / "q4_crosstabs.csv", index=False)

    pd.set_option("display.width", 220)
    print(comp[["model", "cv_macro_f1_mean", "cv_macro_f1_std", "val_macro_f1", "val_accuracy",
                "train_time_s_single_core", "val_inference_time_s"]].round(4).to_string(index=False))
    print(pd.DataFrame(agree).to_string(index=False))
    print(pd.DataFrame(group_rows).round(4).to_string(index=False))
    print(pd.DataFrame(assoc).round(4).to_string(index=False))


def prediction_checks(comp, oof_df, val_df, q2_oof, q2_val, sp, y, y_val, fold_id):
    """OOF vs CV consistency and row alignment of the stored prediction files with splits.json."""
    rows = []
    for _, r in comp.iterrows():
        m = r["model"]
        per_fold = fold_f1(y, oof_df[f"{m}_pred"].to_numpy(), fold_id)
        rows.append({"model": m, "cv_macro_f1_mean_tuning": r["cv_macro_f1_mean"],
                     "oof_fold_mean_macro_f1": per_fold.mean(),
                     "abs_diff_fold_mean_vs_tuning": abs(per_fold.mean() - r["cv_macro_f1_mean"]),
                     "oof_pooled_macro_f1": r["oof_macro_f1"],
                     "abs_diff_pooled_vs_tuning": abs(r["oof_macro_f1"] - r["cv_macro_f1_mean"]),
                     "oof_rows": len(oof_df), "oof_missing_proba": int(oof_df[f"{m}_proba"].isna().sum()),
                     "val_rows": len(val_df), "val_missing_proba": int(val_df[f"{m}_proba"].isna().sum())})
    checks = pd.DataFrame(rows)
    align = {
        "oof raw_index == splits.json train order": bool((oof_df["raw_index"].to_numpy() == sp["train"]).all()),
        "val raw_index == splits.json val order": bool((val_df["raw_index"].to_numpy() == sp["val"]).all()),
        "oof y_true == train labels": bool((oof_df["y_true"].to_numpy() == y).all()),
        "val y_true == validation labels": bool((val_df["y_true"].to_numpy() == y_val).all()),
        "oof fold == cv_folds_train.json": bool((oof_df["fold"].to_numpy() == fold_id).all()),
        "Q2 OOF raw_index/fold/y_true == Q4 OOF": bool(
            (q2_oof[["raw_index", "fold", "y_true"]].to_numpy() == oof_df[["raw_index", "fold", "y_true"]]
             .to_numpy()).all()),
        "Q2 val raw_index/y_true == Q4 val": bool(
            (q2_val[["raw_index", "y_true"]].to_numpy() == val_df[["raw_index", "y_true"]].to_numpy()).all()),
        "no overlap train/val/test raw indices": len(set(sp["train"]) & set(sp["val"])) == 0
        and len(set(sp["train"]) & set(sp["test"])) == 0 and len(set(sp["val"]) & set(sp["test"])) == 0,
    }
    al = pd.DataFrame({"check": list(align), "passed": list(align.values())})
    checks.to_csv(TABLES_DIR / "q4_prediction_checks.csv", index=False)
    al.to_csv(TABLES_DIR / "q4_prediction_alignment.csv", index=False)
    print(checks.round(6).to_string(index=False))
    print(al.to_string(index=False))
    if not al["passed"].all():
        raise RuntimeError("Prediction files are not aligned with splits.json")


def plot_comparison(comp):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    y = np.arange(len(comp))[::-1]
    c = [MODEL_COLORS[m] for m in comp["model"]]
    axes[0].errorbar(comp["cv_macro_f1_mean"], y, xerr=comp["cv_macro_f1_std"], fmt="none",
                     ecolor=COLORS["muted"], capsize=3)
    axes[0].scatter(comp["cv_macro_f1_mean"], y, color=c, s=60, zorder=3, label="CV mean ± SD")
    axes[0].scatter(comp["val_macro_f1"], y, color=c, s=60, marker="D", facecolors="white", linewidths=2,
                    zorder=3, label="validation")
    axes[0].set_title("Macro-F1 (threshold 0.5)", loc="left", fontsize=10)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=COLORS["muted"], markersize=7, label="CV mean ± SD"),
        Line2D([], [], marker="D", linestyle="", color=COLORS["muted"], markerfacecolor="white",
               markeredgewidth=2, markersize=7, label="validation")], frameon=False, fontsize=8)
    axes[1].barh(y, comp["train_time_s_single_core"], color=c)
    axes[1].set_xscale("log")
    axes[1].set_title("Training time, full train, 1 core (s, log)", loc="left", fontsize=10)
    axes[2].barh(y, comp["val_inference_time_s"], color=c)
    axes[2].set_xscale("log")
    axes[2].set_title("Inference time, all validation rows (s, log)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_yticks(y, comp["label"], fontsize=8)
        style_axes(ax, grid_axis="x")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("Q4e model comparison", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "q4_model_comparison.png", dpi=200)
    plt.close(fig)


def plot_importance(fi):
    order = (fi[fi["model"] == "forest"].sort_values("perm_importance_mean", ascending=False)["feature"].tolist())
    fig, axes = plt.subplots(2, len(ALL_MODELS), figsize=(4.0 * len(ALL_MODELS), 8.5), sharey=True)
    yy = np.arange(len(order))
    for j, m in enumerate(ALL_MODELS):
        d = fi[fi["model"] == m].set_index("feature").loc[order]
        ax = axes[0, j]
        if m == "logreg":
            ax.text(0.5, 0.5, "no impurity importance\n(linear model)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color=COLORS["muted"])
        else:
            ax.barh(yy, d["impurity_importance"], color=MODEL_COLORS[m])
        ax.set_title(f"{MODEL_LABELS[m]}\nimpurity (one-hot summed)", loc="left", fontsize=9)
        ax = axes[1, j]
        ax.barh(yy, d["perm_importance_mean"], xerr=d["perm_importance_std"], color=MODEL_COLORS[m],
                ecolor=COLORS["muted"], capsize=2)
        ax.axvline(0, color=COLORS["muted"], linewidth=0.8)
        ax.set_title("permutation on validation\n(macro-F1 drop, 10 repeats)", loc="left", fontsize=9)
    for ax in axes.ravel():
        ax.set_yticks(yy, order, fontsize=8)
        style_axes(ax, grid_axis="x")
    axes[0, 0].invert_yaxis()  # y is shared: invert once
    lr_col = ALL_MODELS.index("logreg")
    axes[0, lr_col].grid(False)
    axes[0, lr_col].set_xticks([])  # empty panel: no x scale
    fig.suptitle("Q4e feature importance – raw columns ordered by Random Forest permutation importance",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / "q4_feature_importance.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=N_JOBS, help="worker processes (lower it if memory is short)")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from the stored tables")
    a = ap.parse_args()
    if a.plot_only:
        plot_comparison(pd.read_csv(TABLES_DIR / "q4_model_comparison.csv"))
        plot_importance(pd.read_csv(TABLES_DIR / "q4_feature_importance.csv"))
    else:
        main(a.n_jobs)
