"""Q3e - validation residual analysis (after src.q3_models).

Usage:
    python -m src.q3_residuals

Residual = y_true - y_pred (100k USD); positive = under-prediction.
Target deciles use edges computed on the TRAINING target and are applied to validation rows.

Outputs
    results/tables/q3_top_residuals_val.csv       15 largest |residual| rows (selected model and OLS)
    results/tables/q3_residuals_by_cap.csv        all models, rows at the 5.00001 cap vs below
    results/tables/q3_residuals_by_decile.csv     all models, per training-target decile
    results/figures/q3_pred_vs_actual_residuals.png
    results/figures/q3_residuals_by_decile.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, Q3_FEATURES, Q3_TARGET_CAP, Q3_TARGET_UNIT, TABLES_DIR
from src.plotting import COLORS, style_axes
from src.q3_common import MODEL_COLORS, MODEL_LABELS, MODEL_ORDER, PRED_DIR, load_final_config
from src.q3_data import get_q3_partition

TOP_K = 15


def group_stats(res):
    return {"n": len(res), "mean_residual": res.mean(), "median_residual": np.median(res),
            "mae": np.abs(res).mean(), "rmse": float(np.sqrt(np.mean(res ** 2)))}


def main():
    cfg = load_final_config()
    best = cfg["selected_model"]
    show = [best, "ols"] if best != "ols" else ["ols"]
    X_tr, y_tr = get_q3_partition("train")
    X_val, y_val = get_q3_partition("val")
    pred = pd.read_csv(PRED_DIR / "q3_val_predictions.csv")
    assert np.allclose(pred["y_true"], y_val)
    at_cap = np.isclose(y_val, Q3_TARGET_CAP)

    top = []
    for name in show:
        p = pred[f"{name}_pred"].to_numpy()
        r = y_val - p
        idx = np.argsort(-np.abs(r))[:TOP_K]
        t = X_val.iloc[idx].copy()
        t.insert(0, "rank", np.arange(1, TOP_K + 1))
        t.insert(0, "model", name)
        t.insert(2, "raw_index", pred["raw_index"].to_numpy()[idx])
        t.insert(3, "val_row", idx)
        t["y_true"] = y_val[idx]
        t["y_pred"] = p[idx]
        t["residual"] = r[idx]
        t["abs_residual"] = np.abs(r[idx])
        t["y_true_at_cap"] = at_cap[idx]
        t["unit"] = Q3_TARGET_UNIT
        top.append(t)
    pd.concat(top).to_csv(TABLES_DIR / "q3_top_residuals_val.csv", index=False)

    edges = np.quantile(y_tr, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, y_val, side="right") - 1, 0, 9)
    cap_rows, dec_rows = [], []
    for name in MODEL_ORDER:
        r = y_val - pred[f"{name}_pred"].to_numpy()
        for flag, label in ((True, f"y = {Q3_TARGET_CAP} (cap)"), (False, f"y < {Q3_TARGET_CAP}")):
            cap_rows.append({"model": name, "group": label, **group_stats(r[at_cap == flag])})
        cap_rows.append({"model": name, "group": "all", **group_stats(r)})
        for k in range(10):
            m = dec == k
            dec_rows.append({"model": name, "decile": k + 1, "train_edge_low": edges[k],
                             "train_edge_high": edges[k + 1], "n_at_cap": int((at_cap & m).sum()),
                             **group_stats(r[m])})
    cap_tab = pd.DataFrame(cap_rows)
    cap_tab["unit"] = Q3_TARGET_UNIT
    cap_tab.to_csv(TABLES_DIR / "q3_residuals_by_cap.csv", index=False)
    dec_tab = pd.DataFrame(dec_rows)
    dec_tab["unit"] = Q3_TARGET_UNIT
    dec_tab.to_csv(TABLES_DIR / "q3_residuals_by_decile.csv", index=False)

    plot_scatter(show, pred, y_val, at_cap)
    plot_deciles(dec_tab)
    print(cap_tab.round(4).to_string(index=False))
    print(pd.concat(top)[["model", "rank", "y_true", "y_pred", "residual", "y_true_at_cap"]].round(3)
          .to_string(index=False))


def plot_scatter(show, pred, y, at_cap):
    fig, axes = plt.subplots(len(show), 2, figsize=(12, 5 * len(show)), squeeze=False)
    for row, name in zip(axes, show):
        p = pred[f"{name}_pred"].to_numpy()
        r = y - p
        ax = row[0]
        ax.scatter(y[~at_cap], p[~at_cap], s=5, alpha=0.35, color=MODEL_COLORS[name], linewidths=0,
                   label="y below cap")
        ax.scatter(y[at_cap], p[at_cap], s=9, alpha=0.7, color=COLORS["invalid"], linewidths=0,
                   label=f"y at cap {Q3_TARGET_CAP}")
        lim = [min(y.min(), p.min()) - 0.1, max(y.max(), p.max()) + 0.1]
        ax.plot(lim, lim, color=COLORS["muted"], linestyle="--", linewidth=1)
        ax.set(xlim=lim, ylim=lim, xlabel=f"actual ({Q3_TARGET_UNIT})", ylabel=f"predicted ({Q3_TARGET_UNIT})")
        ax.set_title(f"{MODEL_LABELS[name]} – predicted vs actual (validation)", loc="left", fontsize=10)
        ax = row[1]
        ax.scatter(p[~at_cap], r[~at_cap], s=5, alpha=0.35, color=MODEL_COLORS[name], linewidths=0,
                   label="y below cap")
        ax.scatter(p[at_cap], r[at_cap], s=9, alpha=0.7, color=COLORS["invalid"], linewidths=0,
                   label=f"y at cap {Q3_TARGET_CAP}")
        ax.axhline(0, color=COLORS["muted"], linestyle="--", linewidth=1)
        ax.set(xlabel=f"predicted ({Q3_TARGET_UNIT})", ylabel=f"residual y − ŷ ({Q3_TARGET_UNIT})")
        ax.set_title(f"{MODEL_LABELS[name]} – residual vs predicted (validation)", loc="left", fontsize=10)
        for ax in row:
            style_axes(ax, grid_axis="both")
            ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q3_pred_vs_actual_residuals.png", dpi=200)
    plt.close(fig)


def plot_deciles(dec):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for name in MODEL_ORDER:
        d = dec[dec["model"] == name]
        ls = "--" if name == "dummy" else "-"
        axes[0].plot(d["decile"], d["mean_residual"], marker="o", markersize=4, linestyle=ls,
                     color=MODEL_COLORS[name], linewidth=2, label=MODEL_LABELS[name])
        axes[1].plot(d["decile"], d["rmse"], marker="o", markersize=4, linestyle=ls,
                     color=MODEL_COLORS[name], linewidth=2, label=MODEL_LABELS[name])
    axes[0].axhline(0, color=COLORS["muted"], linewidth=0.8)
    axes[0].set(xlabel="target decile (training-target edges)", ylabel=f"mean residual y − ŷ ({Q3_TARGET_UNIT})")
    axes[1].set(xlabel="target decile (training-target edges)", ylabel=f"RMSE ({Q3_TARGET_UNIT})")
    axes[0].set_title("Bias by target decile – validation", loc="left", fontsize=10)
    axes[1].set_title("RMSE by target decile – validation", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xticks(range(1, 11))
        style_axes(ax, grid_axis="both")
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q3_residuals_by_decile.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
