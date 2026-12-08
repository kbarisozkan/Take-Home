"""Q1e - experimental-protocol diagram.

Usage (after src.q1_split):
    python -m src.q1_protocol_diagram

Output
    results/figures/q1_protocol_diagram.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import CV_FOLDS, DROP_FEATURES, FIGURES_DIR, SEED, SPLITS_JSON
from src.plotting import COLORS

FILL = {"data": "#eef4fc", "train": "#e6f1fd", "val": "#fff1e8", "test": "#fde9e9", "neutral": "#f4f4f4"}
EDGE = {"data": COLORS["valid"], "train": COLORS["valid"], "val": COLORS["alt"],
        "test": COLORS["invalid"], "neutral": COLORS["muted"]}


def box(ax, x, y, w, h, title, body, kind="neutral", lw=1.4, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=lw, linestyle=ls))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=9.5,
            fontweight="bold", color=COLORS["text"])
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=8,
            color=COLORS["text"], linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, p, q, text=None, color=None, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, linewidth=1.3,
                                 color=color or COLORS["muted"], linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + 0.08, (p[1] + q[1]) / 2, text, fontsize=7.5,
                color=COLORS["muted"], va="center", ha="left")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    s = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    n_tr, n_val, n_te = s["sizes"]["train"], s["sizes"]["val"], s["sizes"]["test"]
    n = n_tr + n_val + n_te

    fig, ax = plt.subplots(figsize=(13, 9.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 13.2)
    ax.axis("off")

    box(ax, 3.0, 11.0, 7.0, 1.35, "Raw data",
        f"OpenML Adult v2 (id 1590), {n:,} rows, 14 features + binary target (>50K)\n"
        "stored unchanged in data/raw/ with SHA-256 checksum", "data")
    box(ax, 3.0, 9.35, 7.0, 1.25, "Stratified split  (seed = 42, before any transformation)",
        "two-stage train_test_split: 20 % test, then 25 % of remainder as validation\n"
        "row indices frozen in data/splits.json and reused in Q1–Q5", "neutral")
    arrow(ax, (6.5, 11.0), (6.5, 10.6))

    tr = box(ax, 0.3, 7.25, 4.0, 1.5, f"Training  {n_tr:,} (60 %)",
             "fit preprocessing + models\ncross-validation, hyperparameter search\n"
             "audit statistics for preprocessing decisions", "train", lw=2)
    va = box(ax, 4.5, 7.25, 4.0, 1.5, f"Validation  {n_val:,} (20 %)",
             "never used for fitting\nmodel comparison, error analysis,\nrobustness study, paired bootstrap", "val", lw=2)
    te = box(ax, 8.7, 7.25, 4.0, 1.5, f"Test  {n_te:,} (20 %)  —  LOCKED",
             "not read during development\n(get_partition('test') raises an error)", "test", lw=2, ls="--")
    for x in (2.3, 6.5, 10.7):
        arrow(ax, (6.5, 9.35), (x, 8.75), rad=0.0)

    box(ax, 0.3, 4.1, 4.0, 2.6, f"{CV_FOLDS}-fold StratifiedKFold (seed = {SEED})",
        "Pipeline fitted on training folds only:\n"
        "numeric: median impute → StandardScaler*\n"
        "categorical: impute 'Missing' → OneHot\n(handle_unknown='ignore')\n"
        "→ [feature selection] → model\n"
        "* unscaled variant for tree models", "train")
    arrow(ax, (2.3, 7.25), (2.3, 6.7))
    box(ax, 4.5, 4.1, 4.0, 2.6, "Development on validation",
        "models refit on the full training partition\nscored once per configuration on validation\n"
        "(Q2 error analysis, Q4 permutation\nimportance, Q5 robustness + bootstrap)", "val")
    arrow(ax, (6.5, 7.25), (6.5, 6.7))
    arrow(ax, (4.3, 5.4), (4.5, 5.4), text=None)

    box(ax, 4.5, 1.9, 4.0, 1.6, "Freeze",
        "hyperparameters, preprocessing,\ncandidate list and selection rule fixed\n"
        "before the test partition is read", "neutral", lw=1.8)
    arrow(ax, (6.5, 4.1), (6.5, 3.5))

    box(ax, 8.7, 1.9, 4.0, 1.6, "Final evaluation  (Q5e, once)",
        "all frozen candidates scored on test\nno re-tuning after this step", "test", lw=2)
    arrow(ax, (8.5, 2.7), (8.7, 2.7))
    arrow(ax, (10.7, 7.25), (10.7, 3.5), color=COLORS["invalid"], ls="--",
          text="opened only\nat the end")

    box(ax, 0.3, 1.9, 4.0, 1.6, "Leakage controls",
        "split before fitting any transformer\nall fitted steps inside Pipeline\n"
        f"excluded inputs: {', '.join(DROP_FEATURES)}", "neutral")

    ax.text(0.3, 0.9, "Q1d leakage demonstration (INVALID – demonstration only) uses the training partition "
            "and the same CV folds; its results are not used for model selection.",
            fontsize=8.5, color=COLORS["invalid"], ha="left")
    ax.text(0.3, 12.95, "Experimental protocol – CENG463 take-home (Q1–Q5)", fontsize=13,
            color=COLORS["text"], ha="left", va="center")
    out = FIGURES_DIR / "q1_protocol_diagram.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
