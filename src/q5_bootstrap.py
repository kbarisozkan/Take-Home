"""Q5c - paired bootstrap of macro-F1 differences on validation and out-of-fold predictions.

Usage:
    python -m src.q5_bootstrap

Sampling unit: one example (row). Each resample draws n rows with replacement (n = 9,769 validation
rows or 29,304 OOF training rows); the same resampled rows are used for both models of a pair and for
all pairs (paired design). B = 10,000 resamples, numpy default_rng(42) restarted for each prediction set.
Statistic: macro-F1(GB) - macro-F1(other) at threshold 0.5; 95% percentile interval (2.5th, 97.5th).

Outputs
    results/tables/q5_bootstrap_ci.csv
    results/tables/q5_bootstrap_distributions.csv   all B differences per pair and prediction set
    results/figures/q5_bootstrap_hist.png
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.plotting import COLORS, style_axes
from src.q5_common import B_BOOT, MODEL_LABELS, bootstrap_indices, load_predictions, macro_f1_from_counts

BASE = "gboost"
OTHERS = ["forest", "logreg", "adaboost"]
SETS = {"validation": "val", "oof": "oof"}


def boot_macro_f1(y, preds, b=B_BOOT, seed=SEED):
    """Macro-F1 of every model on the same B instance-level resamples -> dict model -> array (B,)."""
    out = {m: [] for m in preds}
    for idx in bootstrap_indices(len(y), b, seed):
        yb = y[idx]
        for m, p in preds.items():
            pb = p[idx]
            tp = (yb & pb).sum(1)
            fp = (~yb & pb).sum(1)
            fn = (yb & ~pb).sum(1)
            tn = yb.shape[1] - tp - fp - fn
            out[m].append(macro_f1_from_counts(tp, fp, fn, tn))
    return {m: np.concatenate(v) for m, v in out.items()}


def main():
    rows, dists = [], []
    for set_name, kind in SETS.items():
        d = load_predictions(kind)
        y = d["y_true"].to_numpy().astype(bool)
        preds = {m: d[f"{m}_pred"].to_numpy().astype(bool) for m in [BASE] + OTHERS}
        # check the vectorised macro-F1 against sklearn on the first resamples
        first = next(bootstrap_indices(len(y), 3, SEED))
        for r in first:
            v = macro_f1_from_counts(*(lambda yb, pb: ((yb & pb).sum(), (~yb & pb).sum(), (yb & ~pb).sum(),
                                                       (~yb & ~pb).sum()))(y[r], preds[BASE][r]))
            assert abs(v - f1_score(y[r], preds[BASE][r], average="macro")) < 1e-12
        t0 = time.perf_counter()
        bs = boot_macro_f1(y, preds)
        print(f"{set_name}: n={len(y)}, B={B_BOOT} resamples in {time.perf_counter() - t0:.0f}s", flush=True)
        full = {m: f1_score(y, p, average="macro") for m, p in preds.items()}
        for o in OTHERS:
            diff = bs[BASE] - bs[o]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append({"prediction_set": set_name, "comparison": f"{BASE} - {o}",
                         "label": f"{MODEL_LABELS[BASE]} − {MODEL_LABELS[o]}", "n_examples": len(y),
                         "sampling_unit": "example (row), resampled with replacement", "B": B_BOOT,
                         "seed": SEED, "macro_f1_base": full[BASE], "macro_f1_other": full[o],
                         "observed_difference": full[BASE] - full[o], "bootstrap_mean": diff.mean(),
                         "bootstrap_se": diff.std(ddof=1), "ci95_low": lo, "ci95_high": hi,
                         "ci_method": "percentile 2.5/97.5",
                         "share_resamples_diff_le_0": float((diff <= 0).mean())})
            dists.append(pd.DataFrame({"prediction_set": set_name, "comparison": f"{BASE} - {o}",
                                       "resample": np.arange(B_BOOT), "difference": diff}))
    ci = pd.DataFrame(rows)
    ci.to_csv(TABLES_DIR / "q5_bootstrap_ci.csv", index=False)
    dist = pd.concat(dists)
    dist.to_csv(TABLES_DIR / "q5_bootstrap_distributions.csv", index=False)
    plot(ci, dist)
    pd.set_option("display.width", 200)
    print(ci[["prediction_set", "comparison", "observed_difference", "bootstrap_se", "ci95_low", "ci95_high",
              "share_resamples_diff_le_0"]].round(4).to_string(index=False))


def plot(ci, dist):
    fig, axes = plt.subplots(2, len(OTHERS), figsize=(15, 7.5), sharex=True)
    for i, set_name in enumerate(SETS):
        for j, o in enumerate(OTHERS):
            ax = axes[i, j]
            comp = f"{BASE} - {o}"
            v = dist[(dist["prediction_set"] == set_name) & (dist["comparison"] == comp)]["difference"]
            r = ci[(ci["prediction_set"] == set_name) & (ci["comparison"] == comp)].iloc[0]
            ax.hist(v, bins=50, color=COLORS["valid"], alpha=0.85, linewidth=0)
            ax.axvspan(r["ci95_low"], r["ci95_high"], color=COLORS["valid"], alpha=0.10, zorder=0)
            for x in (r["ci95_low"], r["ci95_high"]):
                ax.axvline(x, color=COLORS["valid"], linestyle="--", linewidth=1.2)
            ax.axvline(r["observed_difference"], color=COLORS["text"], linewidth=1.5)
            ax.axvline(0, color=COLORS["muted"], linestyle=":", linewidth=1.2)
            ax.set_title(f"{set_name.upper() if set_name == 'oof' else 'Validation'} (n={r['n_examples']:,}): "
                         f"{r['label']}\nobserved {r['observed_difference']:+.4f}, "
                         f"95% CI [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]", loc="left", fontsize=9)
            ax.set_yticks([])
            style_axes(ax, grid_axis=None)
            if i == 1:
                ax.set_xlabel("bootstrap macro-F1 difference")
    fig.suptitle(f"Q5c paired bootstrap, B={B_BOOT:,}, sampling unit = example; solid = observed, dashed = 95% "
                 f"percentile CI, dotted = 0", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / "q5_bootstrap_hist.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
