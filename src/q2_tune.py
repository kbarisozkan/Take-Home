"""Q2a-b - hyperparameter tuning of Dummy, Logistic Regression, Naive Bayes and k-NN.

Usage:
    python -m src.q2_tune

Protocol (identical for every model)
    data       training partition only (data/splits.json)
    CV         fixed StratifiedKFold(5, shuffle=True, random_state=42) folds (src/cv.py)
    selection  mean CV macro-F1 (refit="f1_macro"); best configuration refit on the full
               training partition
    also kept  accuracy, balanced accuracy, ROC-AUC, average precision (PR-AUC) per candidate

Naive Bayes representations (searched in one grid)
    gaussian   GaussianNB on the scaled one-hot representation (build_preprocessor(scale=True))
    bernoulli  BernoulliNB on binary indicators: numeric features binned in-fold with
               KBinsDiscretizer(quantile, one-hot), categoricals one-hot (build_binned_preprocessor)

Outputs
    results/tables/q2_grids.csv                    search spaces
    results/tables/q2_cv_results_<model>.csv       every candidate, mean/std per metric, times
    results/tables/q2_best_params.csv              best configuration per model + tuning times
    results/tables/q2_nb_representation.csv        best GaussianNB vs best BernoulliNB
    results/figures/q2_tuning_curves.png
    results/models/q2_<model>.joblib               best pipeline refit on the full training partition
    results/models/q2_best_params.json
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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.cv import get_train_folds
from src.data import get_partition
from src.plotting import COLORS, style_axes
from src.preprocessing import build_binned_preprocessor, build_preprocessor
from src.q2_common import MODEL_LABELS, MODEL_ORDER, MODELS_DIR, N_JOBS, model_path

SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
           "roc_auc": "roc_auc", "average_precision": "average_precision"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

LR_C = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
NB_VAR_SMOOTHING = [float(f"{v:.0e}") for v in np.logspace(-11, 1, 13)]
NB_N_BINS = [3, 5, 8, 12, 20, 30, 50]
NB_ALPHA = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
KNN_K = [5, 11, 21, 31, 51, 75]


def searches():
    return {
        "dummy": (Pipeline([("prep", build_preprocessor(scale=True)),
                            ("model", DummyClassifier(strategy="most_frequent"))]),
                  [{}]),
        "logreg": (Pipeline([("prep", build_preprocessor(scale=True)),
                             ("model", LogisticRegression(max_iter=5000))]),
                   [{"model__C": LR_C, "model__class_weight": [None, "balanced"]}]),
        "naive_bayes": (Pipeline([("prep", build_preprocessor(scale=True)), ("model", GaussianNB())]),
                        [{"prep": [build_preprocessor(scale=True)], "model": [GaussianNB()],
                          "model__var_smoothing": NB_VAR_SMOOTHING},
                         {"prep": [build_binned_preprocessor()], "prep__num__bin__n_bins": NB_N_BINS,
                          "model": [BernoulliNB(binarize=None)], "model__alpha": NB_ALPHA}]),
        "knn": (Pipeline([("prep", build_preprocessor(scale=True)), ("model", KNeighborsClassifier())]),
                [{"model__n_neighbors": KNN_K, "model__weights": ["uniform", "distance"],
                  "model__p": [1, 2]}]),
    }


def grid_table():
    rows = [
        ("dummy", "-", "strategy", "most_frequent (fixed, no tuning)"),
        ("logreg", "-", "C", LR_C), ("logreg", "-", "class_weight", [None, "balanced"]),
        ("logreg", "-", "fixed", "solver=lbfgs, L2, max_iter=5000"),
        ("naive_bayes", "gaussian", "var_smoothing", NB_VAR_SMOOTHING),
        ("naive_bayes", "gaussian", "representation", "scaled numeric + one-hot categorical"),
        ("naive_bayes", "bernoulli", "n_bins (KBinsDiscretizer, quantile)", NB_N_BINS),
        ("naive_bayes", "bernoulli", "alpha", NB_ALPHA),
        ("naive_bayes", "bernoulli", "representation", "binned numeric one-hot + one-hot categorical"),
        ("knn", "-", "n_neighbors", KNN_K), ("knn", "-", "weights", ["uniform", "distance"]),
        ("knn", "-", "p (Minkowski)", [1, 2]), ("knn", "-", "fixed", "StandardScaler on numeric inputs"),
    ]
    return pd.DataFrame([{"model": m, "representation": r, "parameter": p,
                          "values": v if isinstance(v, str) else json.dumps(v)} for m, r, p, v in rows])


def readable_params(name, params):
    out = {}
    for k, v in params.items():
        if k == "prep":
            continue
        if k == "model":
            out["representation"] = "gaussian" if isinstance(v, GaussianNB) else "bernoulli"
            continue
        out[k.replace("model__", "").replace("prep__num__bin__", "")] = v
    if name == "naive_bayes" and "representation" not in out:
        out["representation"] = "gaussian"
    return out


def cv_table(name, gs):
    cvr = gs.cv_results_
    rows = []
    for i, params in enumerate(cvr["params"]):
        row = {"model": name, **readable_params(name, params)}
        for m in SCORING:
            row[f"mean_{m}"] = cvr[f"mean_test_{m}"][i]
            row[f"std_{m}"] = cvr[f"std_test_{m}"][i]
        row["rank_f1_macro"] = cvr["rank_test_f1_macro"][i]
        row["mean_fit_time_s"] = cvr["mean_fit_time"][i]
        row["mean_score_time_s"] = cvr["mean_score_time"][i]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rank_f1_macro", kind="stable")


def plot_curves(tables):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    lr = tables["logreg"]
    ax = axes[0]
    for j, cw in enumerate([None, "balanced"]):
        d = lr[lr["class_weight"].isna()] if cw is None else lr[lr["class_weight"] == cw]
        d = d.sort_values("C")
        ax.errorbar(d["C"], d["mean_f1_macro"], yerr=d["std_f1_macro"], marker="o", color=SERIES[j],
                    label=f"class_weight={cw}", linewidth=2, capsize=3, markersize=5)
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_title("Logistic Regression", loc="left", fontsize=10)

    knn = tables["knn"]
    ax = axes[1]
    j = 0
    for w in ["uniform", "distance"]:
        for p in [1, 2]:
            d = knn[(knn["weights"] == w) & (knn["p"] == p)].sort_values("n_neighbors")
            ax.plot(d["n_neighbors"], d["mean_f1_macro"], marker="o", color=SERIES[j], linewidth=2,
                    markersize=5, label=f"weights={w}, p={p}")
            j += 1
    ax.set_xlabel("n_neighbors")
    ax.set_title("k-NN (scaled)", loc="left", fontsize=10)

    nb = tables["naive_bayes"]
    ax = axes[2]
    d = nb[nb["representation"] == "gaussian"].sort_values("var_smoothing")
    ax.errorbar(d["var_smoothing"], d["mean_f1_macro"], yerr=d["std_f1_macro"], marker="o",
                color=SERIES[0], linewidth=2, capsize=3, markersize=5, label="GaussianNB")
    ax.set_xscale("log")
    ax.set_xlabel("var_smoothing")
    ax.set_title("GaussianNB (scaled one-hot)", loc="left", fontsize=10)

    ax = axes[3]
    b = nb[nb["representation"] == "bernoulli"]
    for j, nbins in enumerate(NB_N_BINS):
        d = b[b["n_bins"] == nbins].sort_values("alpha")
        ax.plot(d["alpha"], d["mean_f1_macro"], marker="o", color=SERIES[j], linewidth=2, markersize=5,
                label=f"n_bins={nbins}")
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_title("BernoulliNB (binned indicators)", loc="left", fontsize=10)

    for ax in axes:
        ax.set_ylabel("CV macro-F1 (mean of 5 folds)")
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Q2b tuning – training partition, identical StratifiedKFold(5, seed 42) folds",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES_DIR / "q2_tuning_curves.png", dpi=200)
    plt.close(fig)


def main():
    for d in (TABLES_DIR, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    X, y = get_partition("train")
    folds = get_train_folds(y)
    grid_table().to_csv(TABLES_DIR / "q2_grids.csv", index=False)

    tables, best_rows, best_json = {}, [], {}
    for name in MODEL_ORDER:
        pipe, grid = searches()[name]
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit="f1_macro", cv=folds,
                          n_jobs=N_JOBS, error_score="raise")
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
            gs.fit(X, y)
        wall = time.perf_counter() - t0
        tab = cv_table(name, gs)
        tab.to_csv(TABLES_DIR / f"q2_cv_results_{name}.csv", index=False)
        tables[name] = tab
        joblib.dump(gs.best_estimator_, model_path(name))
        bp = readable_params(name, gs.best_params_)
        i = gs.best_index_
        row = {"model": name, "label": MODEL_LABELS[name], "best_params": json.dumps(bp),
               "n_candidates": len(gs.cv_results_["params"]),
               "n_cv_fits": len(gs.cv_results_["params"]) * len(folds)}
        for m in SCORING:
            row[f"cv_{m}_mean"] = gs.cv_results_[f"mean_test_{m}"][i]
            row[f"cv_{m}_std"] = gs.cv_results_[f"std_test_{m}"][i]
        row.update({"tuning_wall_time_s": wall, "refit_time_s": gs.refit_time_,
                    "sum_cv_fit_time_s": float(np.sum(gs.cv_results_["mean_fit_time"]) * len(folds)),
                    "n_jobs": N_JOBS})
        best_rows.append(row)
        best_json[name] = bp
        print(f"{name:12s} best={bp}  cv_macroF1={row['cv_f1_macro_mean']:.4f}  wall={wall:.1f}s")

    pd.DataFrame(best_rows).to_csv(TABLES_DIR / "q2_best_params.csv", index=False)
    (MODELS_DIR / "q2_best_params.json").write_text(
        json.dumps({"seed": SEED, "selection_metric": "mean CV macro-F1", "best_params": best_json},
                   indent=2), encoding="utf-8")

    nb = tables["naive_bayes"]
    rep = (nb.sort_values("rank_f1_macro").groupby("representation", sort=False).head(1)
           .assign(selected=lambda d: d["rank_f1_macro"] == 1))
    rep.to_csv(TABLES_DIR / "q2_nb_representation.csv", index=False)
    plot_curves(tables)


if __name__ == "__main__":
    main()
