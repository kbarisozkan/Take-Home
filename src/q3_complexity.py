"""Q3c - complexity and learning curves (after src.q3_models).

Usage:
    python -m src.q3_complexity

Curves (same KFold(5, seed 42) folds as Q3b)
    polynomial degree 1-4: PolynomialFeatures -> StandardScaler -> OLS, and the same with a
        weak Ridge (alpha = POLY_RIDGE_ALPHA)
    decision-tree depth 1-25 (min_samples_leaf=1, random_state=42)
    For every setting: mean training-fold RMSE, mean CV RMSE (+/- std), RMSE of the model refit on
    the full training partition (train and validation).
Learning curves: OLS, frozen Decision Tree and frozen Random Forest (src.q3_models), training
    sizes 10 %-100 % of each CV training fold, shuffled with seed 42.

Outputs
    results/tables/q3_complexity_polynomial.csv
    results/tables/q3_complexity_tree_depth.csv
    results/tables/q3_learning_curves.csv
    results/figures/q3_complexity_curves.png
    results/figures/q3_learning_curves.png
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import FIGURES_DIR, Q3_TARGET_UNIT, SEED, TABLES_DIR
from src.plotting import COLORS, style_axes
from src.q3_common import MODEL_LABELS, N_JOBS, load_model, regression_metrics
from src.q3_data import get_q3_folds, get_q3_partition

DEGREES = [1, 2, 3, 4]
POLY_RIDGE_ALPHA = 1.0
DEPTHS = list(range(1, 26))
TRAIN_SIZES = np.linspace(0.1, 1.0, 8)


def curve_point(est, X_tr, y_tr, X_val, y_val, folds):
    cv = cross_validate(est, X_tr, y_tr, cv=folds, scoring="neg_root_mean_squared_error",
                        return_train_score=True, n_jobs=N_JOBS)
    fitted = clone(est).fit(X_tr, y_tr)
    return {"train_fold_rmse_mean": -cv["train_score"].mean(),
            "cv_rmse_mean": -cv["test_score"].mean(), "cv_rmse_std": cv["test_score"].std(),
            "cv_rmse_median": float(np.median(-cv["test_score"])), "cv_rmse_max": float((-cv["test_score"]).max()),
            "full_train_rmse": regression_metrics(y_tr, fitted.predict(X_tr))["rmse"],
            "val_rmse": regression_metrics(y_val, fitted.predict(X_val))["rmse"]}


def poly_pipe(degree, model):
    return Pipeline([("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                     ("scale", StandardScaler()), ("model", model)])


def main():
    X_tr, y_tr = get_q3_partition("train")
    X_val, y_val = get_q3_partition("val")
    folds = get_q3_folds(y_tr)

    poly_rows = []
    for d in DEGREES:
        for mname, model in (("OLS", LinearRegression()), (f"Ridge(alpha={POLY_RIDGE_ALPHA:g})",
                                                            Ridge(alpha=POLY_RIDGE_ALPHA))):
            t0 = time.perf_counter()
            r = curve_point(poly_pipe(d, model), X_tr, y_tr, X_val, y_val, folds)
            n_feat = PolynomialFeatures(degree=d, include_bias=False).fit(X_tr).n_output_features_
            poly_rows.append({"model": mname, "degree": d, "n_features": n_feat, **r,
                              "time_s": time.perf_counter() - t0})
            print(f"poly d={d} {mname}: CV {r['cv_rmse_mean']:.4g} val {r['val_rmse']:.4g}")
    poly = pd.DataFrame(poly_rows)
    poly["unit"] = Q3_TARGET_UNIT
    poly.to_csv(TABLES_DIR / "q3_complexity_polynomial.csv", index=False)

    depth_rows = []
    for d in DEPTHS:
        r = curve_point(DecisionTreeRegressor(max_depth=d, random_state=SEED), X_tr, y_tr, X_val, y_val, folds)
        depth_rows.append({"max_depth": d, **r})
    depth = pd.DataFrame(depth_rows)
    depth["unit"] = Q3_TARGET_UNIT
    depth.to_csv(TABLES_DIR / "q3_complexity_tree_depth.csv", index=False)

    lc_rows = []
    for name in ("ols", "tree", "forest"):
        est = load_model(name)
        t0 = time.perf_counter()
        sizes, tr, te = learning_curve(clone(est), X_tr, y_tr, cv=folds, train_sizes=TRAIN_SIZES,
                                       scoring="neg_root_mean_squared_error", shuffle=True,
                                       random_state=SEED, n_jobs=N_JOBS)
        for s, a, b in zip(sizes, tr, te):
            lc_rows.append({"model": name, "n_train": int(s), "train_rmse_mean": -a.mean(),
                            "train_rmse_std": a.std(), "cv_rmse_mean": -b.mean(), "cv_rmse_std": b.std()})
        print(f"learning curve {name}: {time.perf_counter() - t0:.1f}s")
    lc = pd.DataFrame(lc_rows)
    lc["unit"] = Q3_TARGET_UNIT
    lc.to_csv(TABLES_DIR / "q3_learning_curves.csv", index=False)

    plot_complexity(poly, depth)
    plot_learning(lc)


def _band(ax, x, mean, std, color):
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def plot_complexity(poly, depth):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, mname in zip(axes[:2], poly["model"].unique()):
        d = poly[poly["model"] == mname]
        ax.plot(d["degree"], d["train_fold_rmse_mean"], marker="o", color=COLORS["valid"], linewidth=2,
                label="training folds (mean)")
        ax.plot(d["degree"], d["cv_rmse_mean"], marker="o", color=COLORS["alt"], linewidth=2,
                label="CV held-out folds (mean ± SD)")
        _band(ax, d["degree"], d["cv_rmse_mean"], d["cv_rmse_std"], COLORS["alt"])
        ax.plot(d["degree"], d["val_rmse"], marker="s", color="#00b894", linewidth=2, linestyle="--",
                label="validation (refit on full train)")
        ax.set_yscale("log")
        ax.set_xticks(DEGREES)
        ax.set(xlabel="polynomial degree", ylabel=f"RMSE ({Q3_TARGET_UNIT}, log scale)")
        ax.set_title(f"Polynomial + scaler + {mname}", loc="left", fontsize=10)
    ax = axes[2]
    ax.plot(depth["max_depth"], depth["train_fold_rmse_mean"], marker="o", markersize=4,
            color=COLORS["valid"], linewidth=2, label="training folds (mean)")
    ax.plot(depth["max_depth"], depth["cv_rmse_mean"], marker="o", markersize=4, color=COLORS["alt"],
            linewidth=2, label="CV held-out folds (mean ± SD)")
    _band(ax, depth["max_depth"], depth["cv_rmse_mean"], depth["cv_rmse_std"], COLORS["alt"])
    ax.plot(depth["max_depth"], depth["val_rmse"], marker="s", markersize=4, color="#00b894",
            linewidth=2, linestyle="--", label="validation (refit on full train)")
    best = depth.loc[depth["cv_rmse_mean"].idxmin()]
    ax.axvline(best["max_depth"], color=COLORS["muted"], linestyle=":", linewidth=1)
    ax.annotate(f"min CV RMSE at depth {int(best['max_depth'])}", (best["max_depth"], best["cv_rmse_mean"]),
                xytext=(6, 18), textcoords="offset points", fontsize=8)
    ax.set(xlabel="max_depth (min_samples_leaf=1)", ylabel=f"RMSE ({Q3_TARGET_UNIT})")
    ax.set_title("Decision tree depth", loc="left", fontsize=10)
    for ax in axes:
        style_axes(ax, grid_axis="both")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Q3c complexity curves – KFold(5, seed 42) on the training partition", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES_DIR / "q3_complexity_curves.png", dpi=200)
    plt.close(fig)


def plot_learning(lc):
    models = list(lc["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.3), sharey=True)
    for ax, name in zip(axes, models):
        d = lc[lc["model"] == name]
        ax.plot(d["n_train"], d["train_rmse_mean"], marker="o", color=COLORS["valid"], linewidth=2,
                label="training subset")
        _band(ax, d["n_train"], d["train_rmse_mean"], d["train_rmse_std"], COLORS["valid"])
        ax.plot(d["n_train"], d["cv_rmse_mean"], marker="o", color=COLORS["alt"], linewidth=2,
                label="CV held-out fold")
        _band(ax, d["n_train"], d["cv_rmse_mean"], d["cv_rmse_std"], COLORS["alt"])
        ax.set(xlabel="training examples", ylabel=f"RMSE ({Q3_TARGET_UNIT})")
        ax.set_title(f"{MODEL_LABELS[name]} (frozen configuration)", loc="left", fontsize=10)
        style_axes(ax, grid_axis="both")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Q3c learning curves – mean ± SD over 5 folds", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "q3_learning_curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
