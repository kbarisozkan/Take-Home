"""Q5e - single final evaluation of all frozen Adult candidates on the locked test partition.

Usage (ONCE, after src.run_q5 has written results/models/q5_final_selection.json):
    python -m src.q5_final_test

Safeguards
    * refuses to run if q5_test_evaluation_log.json or q5_test_metrics.csv already exists
    * verifies the SHA-256 of every frozen model file and of the data/split/prediction/input files
      recorded in q5_final_selection.json; aborts on any difference
    * models are used exactly as frozen (trained on the training partition, threshold 0.5); nothing is
      re-tuned, re-selected or changed after this evaluation

Outputs
    results/tables/q5_test_metrics.csv                 all candidates incl. Dummy
    results/tables/q5_test_per_class.csv               precision / recall / F1 / support per class
    results/tables/q5_test_confusion.csv               confusion matrices (long format)
    results/tables/q5_test_bootstrap_ci_selected.csv   selected model: 95% percentile CI, B=10,000, seed 42
    results/predictions/q5_test_predictions.csv
    results/figures/q5_test_results.png
    results/models/q5_test_evaluation_log.json
"""
import json
import sys
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import FIGURES_DIR, ROOT, SEED, TABLES_DIR
from src.data import get_test_partition, load_splits, sha256_of
from src.metrics import CLASS_NAMES, per_class_table, summary_metrics
from src.plotting import COLORS, style_axes
from src.q5_common import (
    B_BOOT, CANDIDATES, FREEZE_JSON, MODEL_COLORS, MODEL_LABELS, PRED_DIR, TEST_LOG, THRESHOLD,
    bootstrap_indices, load_candidate, macro_f1_from_counts,
)

OUT = TABLES_DIR / "q5_test_metrics.csv"


def verify(cfg):
    bad = []
    for m, c in cfg["candidates"].items():
        if sha256_of(ROOT / c["file"]) != c["sha256"]:
            bad.append(c["file"])
    for f, h in cfg["file_sha256"].items():
        if sha256_of(ROOT / f) != h:
            bad.append(f)
    if bad:
        sys.exit("Frozen files changed after q5_final_selection.json was written: " + ", ".join(bad))


def bootstrap_selected(y, proba):
    pred = proba >= THRESHOLD
    yb_all = y.astype(bool)
    stats = {k: [] for k in ("accuracy", "macro_f1", "balanced_accuracy", "precision_>50K", "recall_>50K",
                             "f1_>50K", "precision_<=50K", "recall_<=50K", "f1_<=50K", "roc_auc", "pr_auc")}
    for idx in bootstrap_indices(len(y), B_BOOT, SEED):
        yb, pb = yb_all[idx], pred[idx]
        tp = (yb & pb).sum(1)
        fp = (~yb & pb).sum(1)
        fn = (yb & ~pb).sum(1)
        tn = yb.shape[1] - tp - fp - fn
        with np.errstate(invalid="ignore", divide="ignore"):
            stats["accuracy"].append((tp + tn) / yb.shape[1])
            stats["macro_f1"].append(macro_f1_from_counts(tp, fp, fn, tn))
            stats["balanced_accuracy"].append((tp / (tp + fn) + tn / (tn + fp)) / 2)
            stats["precision_>50K"].append(tp / (tp + fp))
            stats["recall_>50K"].append(tp / (tp + fn))
            stats["f1_>50K"].append(2 * tp / (2 * tp + fp + fn))
            stats["precision_<=50K"].append(tn / (tn + fn))
            stats["recall_<=50K"].append(tn / (tn + fp))
            stats["f1_<=50K"].append(2 * tn / (2 * tn + fn + fp))
        pr = proba[idx]
        stats["roc_auc"].append(np.array([roc_auc_score(a, b) for a, b in zip(yb, pr)]))
        stats["pr_auc"].append(np.array([average_precision_score(a, b) for a, b in zip(yb, pr)]))
    return {k: np.concatenate(v) for k, v in stats.items()}


def main():
    if TEST_LOG.exists() or OUT.exists():
        sys.exit("The Adult test set has already been evaluated once (q5_test_evaluation_log.json / "
                 "q5_test_metrics.csv exist). Not running again.")
    if not FREEZE_JSON.exists():
        sys.exit("q5_final_selection.json not found: run src.run_q5 first to freeze the selection.")
    cfg = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    verify(cfg)
    sel = cfg["selected_model"]

    X_te, y_te = get_test_partition(final_evaluation=True)
    t0 = time.perf_counter()
    rows, per_class, conf = [], [], []
    preds = pd.DataFrame({"test_row": np.arange(len(y_te)), "raw_index": load_splits()["test"], "y_true": y_te})
    for m in CANDIDATES:
        proba = load_candidate(m).predict_proba(X_te)[:, 1]
        pred = (proba >= THRESHOLD).astype(int)
        preds[f"{m}_proba"], preds[f"{m}_pred"] = proba, pred
        s = summary_metrics(y_te, pred, proba)
        rows.append({"model": m, "label": MODEL_LABELS[m], "selected": m == sel,
                     "params": json.dumps(cfg["candidates"][m]["params"]),
                     "weighted_score_at_freeze": cfg["weighted_scores"].get(m, np.nan),
                     **{f"test_{k}": v for k, v in s.items()}})
        pc = per_class_table(y_te, pred)
        pc.insert(0, "model", m)
        per_class.append(pc)
        for t in (0, 1):
            for p in (0, 1):
                conf.append({"model": m, "true_class": CLASS_NAMES[t], "predicted_class": CLASS_NAMES[p],
                             "count": int(((y_te == t) & (pred == p)).sum())})
    tab = pd.DataFrame(rows)
    boot = bootstrap_selected(y_te, preds[f"{sel}_proba"].to_numpy())
    pc_sel = pd.concat(per_class).set_index(["model", "class"])
    point = {"accuracy": tab.set_index("model").loc[sel, "test_accuracy"],
             "macro_f1": tab.set_index("model").loc[sel, "test_macro_f1"],
             "balanced_accuracy": tab.set_index("model").loc[sel, "test_balanced_accuracy"],
             "roc_auc": tab.set_index("model").loc[sel, "test_roc_auc"],
             "pr_auc": tab.set_index("model").loc[sel, "test_pr_auc"]}
    for cls in (">50K", "<=50K"):
        for k in ("precision", "recall", "f1"):
            point[f"{k}_{cls}"] = pc_sel.loc[(sel, cls), k]
    ci = pd.DataFrame([{"model": sel, "metric": k, "point_estimate": point[k], "bootstrap_mean": np.nanmean(v),
                        "bootstrap_se": np.nanstd(v, ddof=1),
                        "ci95_low": np.nanpercentile(v, 2.5), "ci95_high": np.nanpercentile(v, 97.5),
                        "B": B_BOOT, "seed": SEED, "sampling_unit": "test example (row), with replacement",
                        "ci_method": "percentile 2.5/97.5"} for k, v in boot.items()])

    tab.to_csv(OUT, index=False)
    pd.concat(per_class).to_csv(TABLES_DIR / "q5_test_per_class.csv", index=False)
    pd.DataFrame(conf).to_csv(TABLES_DIR / "q5_test_confusion.csv", index=False)
    ci.to_csv(TABLES_DIR / "q5_test_bootstrap_ci_selected.csv", index=False)
    preds.to_csv(PRED_DIR / "q5_test_predictions.csv", index=False)
    plot(tab, pd.DataFrame(conf), sel)
    TEST_LOG.write_text(json.dumps({
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_test": int(len(y_te)), "selected_model": sel, "selection_rule": cfg["selection_rule"],
        "final_selection_frozen_utc": cfg["frozen_utc"], "final_selection_sha256": sha256_of(FREEZE_JSON),
        "runtime_s": round(time.perf_counter() - t0, 1),
        "note": "single evaluation of frozen models; nothing re-tuned, re-selected or changed after this step",
    }, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(tab[["model", "selected", "test_accuracy", "test_macro_f1", "test_roc_auc", "test_pr_auc", "test_tn",
               "test_fp", "test_fn", "test_tp"]].round(4).to_string(index=False))
    print(ci[["metric", "point_estimate", "ci95_low", "ci95_high"]].round(4).to_string(index=False))


def plot(tab, conf, sel):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    d = tab.sort_values("test_macro_f1")
    yy = np.arange(len(d))
    ax = axes[0]
    ax.scatter(d["test_macro_f1"], yy, color=[MODEL_COLORS[m] for m in d["model"]], s=60, zorder=3,
               label="macro-F1")
    ax.scatter(d["test_accuracy"], yy, color=[MODEL_COLORS[m] for m in d["model"]], s=60, marker="D",
               facecolors="white", linewidths=2, zorder=3, label="accuracy")
    ax.set_yticks(yy, [MODEL_LABELS[m] + ("  (selected)" if m == sel else "") for m in d["model"]], fontsize=9)
    ax.set_xlabel("test score (threshold 0.5)")
    ax.set_title("Test macro-F1 (filled) and accuracy (open) – all frozen candidates", loc="left", fontsize=10)
    style_axes(ax, grid_axis="x")
    ax = axes[1]
    c = conf[conf["model"] == sel].pivot(index="true_class", columns="predicted_class", values="count")
    c = c.loc[["<=50K", ">50K"], ["<=50K", ">50K"]]
    ax.imshow(c.to_numpy(), cmap="Blues")
    for i in range(2):
        for j in range(2):
            v = c.to_numpy()[i, j]
            ax.text(j, i, f"{v:,}\n({v / c.to_numpy()[i].sum():.1%} of row)", ha="center", va="center",
                    fontsize=10, color="white" if v > c.to_numpy().max() / 2 else COLORS["text"])
    ax.set_xticks([0, 1], c.columns)
    ax.set_yticks([0, 1], c.index)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(f"Confusion matrix – {MODEL_LABELS[sel]} (selected)", loc="left", fontsize=10)
    fig.suptitle("Q5e single final evaluation on the locked test partition", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES_DIR / "q5_test_results.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
