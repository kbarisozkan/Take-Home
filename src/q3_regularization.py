"""Q3d - Ridge / Lasso regularization analysis (after src.q3_models).

Usage:
    python -m src.q3_regularization

Uses the CV results of the alpha grids from src.q3_models (same KFold(5, seed 42) folds) and refits
StandardScaler -> Ridge / Lasso on the full training partition for every alpha of the grid to trace
standardized coefficients.

Outputs
    results/tables/q3_coefficients.csv          OLS / Ridge / Lasso coefficients (standardized and
                                                original feature units) at the tuned alphas
    results/tables/q3_coefficient_paths.csv     coefficient of every feature at every alpha
    results/tables/q3_correlated_pairs.csv      AveRooms-AveBedrms and Latitude-Longitude
    results/figures/q3_regularization_cv.png    CV RMSE vs alpha (Ridge, Lasso)
    results/figures/q3_coefficient_paths.png    coefficient paths + Lasso non-zero count vs alpha
    results/figures/q3_correlated_pairs.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, Q3_FEATURES, Q3_TARGET, Q3_TARGET_UNIT, TABLES_DIR
from src.plotting import COLORS, style_axes
from src.q3_common import load_model
from src.q3_data import get_q3_partition
from src.q3_models import LASSO_ALPHAS, RIDGE_ALPHAS

PAIR_FEATURES = {"AveRooms": "#257de0", "AveBedrms": "#f47230", "Latitude": "#00b894",
                 "Longitude": "#6a4ce2"}
ZERO_TOL = 1e-10


def coef_of(pipe):
    scaler, model = pipe.named_steps["scale"], pipe.named_steps["model"]
    std = model.coef_
    return std, std / scaler.scale_, model.intercept_ - np.sum(std * scaler.mean_ / scaler.scale_)


def paths(X, y):
    rows = []
    for name, alphas, make in (("ridge", RIDGE_ALPHAS, lambda a: Ridge(alpha=a)),
                               ("lasso", LASSO_ALPHAS, lambda a: Lasso(alpha=a, max_iter=100_000, tol=1e-6))):
        for a in alphas:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                p = Pipeline([("scale", StandardScaler()), ("model", make(a))]).fit(X, y)
            std, _, _ = coef_of(p)
            rows.append({"model": name, "alpha": a, **dict(zip(Q3_FEATURES, std)),
                         "n_nonzero": int((np.abs(std) > ZERO_TOL).sum()),
                         "l2_norm": float(np.linalg.norm(std)), "l1_norm": float(np.abs(std).sum())})
    return pd.DataFrame(rows)


def main():
    X_tr, y_tr = get_q3_partition("train")
    cvr = {n: pd.read_csv(TABLES_DIR / f"q3_cv_results_{n}.csv").sort_values("alpha") for n in ("ridge", "lasso")}
    models = {n: load_model(n) for n in ("ols", "ridge", "lasso")}
    vif = pd.read_csv(TABLES_DIR / "q3_vif_train.csv").set_index("feature")

    rows = []
    for name, pipe in models.items():
        std, orig, intercept = coef_of(pipe)
        alpha = pipe.named_steps["model"].get_params().get("alpha", 0.0) if name != "ols" else 0.0
        for f, s, o in zip(Q3_FEATURES, std, orig):
            rows.append({"model": name, "alpha": alpha, "feature": f, "coef_standardized": s,
                         "coef_original_units": o, "is_zero": abs(s) <= ZERO_TOL})
        rows.append({"model": name, "alpha": alpha, "feature": "(intercept, original units)",
                     "coef_standardized": pipe.named_steps["model"].intercept_,
                     "coef_original_units": intercept, "is_zero": False})
    coefs = pd.DataFrame(rows)
    coefs.to_csv(TABLES_DIR / "q3_coefficients.csv", index=False)
    wide = coefs[coefs["feature"].isin(Q3_FEATURES)].pivot(index="feature", columns="model",
                                                           values="coef_standardized")[["ols", "ridge", "lasso"]]

    path = paths(X_tr, y_tr)
    path.to_csv(TABLES_DIR / "q3_coefficient_paths.csv", index=False)

    pairs = []
    for f1, f2 in (("AveRooms", "AveBedrms"), ("Latitude", "Longitude")):
        pr = X_tr[f1].corr(X_tr[f2])
        sr = X_tr[f1].corr(X_tr[f2], method="spearman")
        for f in (f1, f2):
            pairs.append({"pair": f"{f1}~{f2}", "feature": f, "pearson_train": pr, "spearman_train": sr,
                          "vif_train": vif.loc[f, "vif"],
                          **{f"{m}_coef_standardized": wide.loc[f, m] for m in ("ols", "ridge", "lasso")}})
    pd.DataFrame(pairs).to_csv(TABLES_DIR / "q3_correlated_pairs.csv", index=False)

    plot_cv(cvr, models)
    plot_paths(path, models)
    plot_pairs(X_tr, y_tr)
    print(wide.round(4).to_string())
    print(pd.DataFrame(pairs).round(4).to_string(index=False))


def plot_cv(cvr, models):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, name, color in ((axes[0], "ridge", "#f47230"), (axes[1], "lasso", "#00b894")):
        d = cvr[name]
        ax.plot(d["alpha"], d["cv_rmse_mean"], marker="o", markersize=3.5, color=color, linewidth=2,
                label="CV RMSE (mean ± SD)")
        ax.fill_between(d["alpha"], d["cv_rmse_mean"] - d["cv_rmse_std"],
                        d["cv_rmse_mean"] + d["cv_rmse_std"], color=color, alpha=0.15, linewidth=0)
        a_best = models[name].named_steps["model"].alpha
        best = d.loc[np.isclose(d["alpha"], a_best)].iloc[0]
        ax.axvline(a_best, color=COLORS["muted"], linestyle=":", linewidth=1)
        ax.annotate(f"best alpha = {a_best:.3g}\nCV RMSE = {best['cv_rmse_mean']:.4f}",
                    (a_best, best["cv_rmse_mean"]), xytext=(8, 30), textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
        ax.set(xlabel="alpha", ylabel=f"CV RMSE ({Q3_TARGET_UNIT})")
        ax.set_title(f"{name.capitalize()} – KFold(5, seed 42), training partition", loc="left", fontsize=10)
        style_axes(ax, grid_axis="both")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q3_regularization_cv.png", dpi=200)
    plt.close(fig)


def spread(values, min_gap):
    """Label positions: same order as the values, at least min_gap apart (avoids overlaps)."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        pos[b] = max(pos[b], pos[a] + min_gap)
    return pos


def plot_paths(path, models):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, name in ((axes[0], "ridge"), (axes[1], "lasso")):
        d = path[path["model"] == name]
        for f in Q3_FEATURES:
            c = PAIR_FEATURES.get(f, "#b0b0b0")
            lw = 2.2 if f in PAIR_FEATURES else 1.3
            ax.plot(d["alpha"], d[f], color=c, linewidth=lw)
        label_y = spread([d[f].iloc[0] for f in Q3_FEATURES], min_gap=0.055)
        for f, ly in zip(Q3_FEATURES, label_y):
            ax.annotate(f, (d["alpha"].iloc[0], d[f].iloc[0]), xytext=(d["alpha"].iloc[0] / 2.5, ly),
                        textcoords="data", ha="right", va="center", fontsize=7, color=COLORS["text"])
        ax.axhline(0, color=COLORS["muted"], linewidth=0.8)
        ax.axvline(models[name].named_steps["model"].alpha, color=COLORS["muted"], linestyle=":", linewidth=1)
        ax.set_xscale("log")
        lo = d["alpha"].min()
        ax.set_xlim(lo / 60, d["alpha"].max() * 1.5)
        ax.set(xlabel="alpha (dotted = CV-selected)", ylabel="standardized coefficient")
        ax.set_title(f"{name.capitalize()} coefficient paths (colored = correlated pairs)", loc="left", fontsize=10)
        style_axes(ax, grid_axis="both")
    ax = axes[2]
    for name, color in (("lasso", "#00b894"), ("ridge", "#f47230")):
        d = path[path["model"] == name]
        ax.step(d["alpha"], d["n_nonzero"], where="mid", color=color, linewidth=2, label=name.capitalize())
    ax.axvline(models["lasso"].named_steps["model"].alpha, color=COLORS["muted"], linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(range(0, len(Q3_FEATURES) + 1))
    ax.set(xlabel="alpha", ylabel=f"non-zero coefficients (|coef| > {ZERO_TOL:g})")
    ax.set_title("Sparsity vs alpha", loc="left", fontsize=10)
    style_axes(ax, grid_axis="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q3_coefficient_paths.png", dpi=200)
    plt.close(fig)


def plot_pairs(X, y):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.scatter(X["AveRooms"], X["AveBedrms"], s=4, alpha=0.35, color=COLORS["valid"], linewidths=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="AveRooms (log)", ylabel="AveBedrms (log)")
    ax.set_title(f"AveRooms vs AveBedrms – Pearson {X['AveRooms'].corr(X['AveBedrms']):.3f}, "
                 f"Spearman {X['AveRooms'].corr(X['AveBedrms'], method='spearman'):.3f}", loc="left", fontsize=9)
    ax = axes[1]
    sc = ax.scatter(X["Longitude"], X["Latitude"], c=y, s=4, cmap="Blues", alpha=0.7, linewidths=0)
    fig.colorbar(sc, ax=ax, label=f"{Q3_TARGET} ({Q3_TARGET_UNIT})")
    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.set_title(f"Latitude vs Longitude – Pearson {X['Latitude'].corr(X['Longitude']):.3f}, "
                 f"Spearman {X['Latitude'].corr(X['Longitude'], method='spearman'):.3f}", loc="left", fontsize=9)
    for ax in axes:
        style_axes(ax, grid_axis="both")
    fig.suptitle("Q3d correlated predictor pairs – training partition", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES_DIR / "q3_correlated_pairs.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
