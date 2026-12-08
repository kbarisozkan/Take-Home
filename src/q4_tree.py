"""Q4b - Decision tree: split criterion comparison and an interpretable depth-3 tree.

Usage (after src.q4_tune):
    python -m src.q4_tree

The depth-3 tree uses the CV-selected criterion, max_depth=3, random_state=42, the unscaled
preprocessing, and is fitted on the full training partition (for visualisation; it is not one of
the tuned candidates).

Outputs
    results/tables/q4_tree_criterion.csv          best CV configuration per criterion
    results/tables/q4_tree_criterion_by_depth.csv best CV macro-F1 per criterion x max_depth
    results/tables/q4_tree_depth3_rules.txt       export_text rules (readable feature names)
    results/tables/q4_tree_depth3_leaves.csv      leaf path, train/validation counts and class shares
    results/tables/q4_tree_depth3_summary.csv
    results/figures/q4_tree_criterion.png
    results/figures/q4_tree_depth3.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from src.config import FIGURES_DIR, SEED, TABLES_DIR
from src.data import get_partition
from src.metrics import summary_metrics
from src.plotting import COLORS, style_axes
from src.preprocessing import build_preprocessor
from src.q4_common import load_best_params, original_column_map, readable_names

CRIT_COLORS = {"gini": "#257de0", "entropy": "#f47230"}


def condition(raw_col, name, readable, thr, left):
    if raw_col != name:  # one-hot indicator, threshold 0.5
        cat = readable.split(" = ", 1)[1]
        return f"{raw_col} {'!=' if left else '=='} {cat}"
    return f"{name} {'<=' if left else '>'} {thr:.4g}"


def leaf_paths(tree, raw, names, readable):
    t = tree.tree_
    paths = {}

    def walk(node, conds):
        if t.children_left[node] == -1:
            paths[node] = conds
            return
        f, thr = t.feature[node], t.threshold[node]
        walk(t.children_left[node], conds + [condition(raw[f], names[f], readable[f], thr, True)])
        walk(t.children_right[node], conds + [condition(raw[f], names[f], readable[f], thr, False)])

    walk(0, [])
    return paths


def main():
    cv = pd.read_csv(TABLES_DIR / "q4_cv_results_tree.csv")
    cv["max_depth_label"] = cv["max_depth"].fillna(-1).astype(int).astype(str).replace("-1", "None")
    best_per_crit = cv.sort_values("cv_f1_macro_mean", ascending=False).groupby("criterion").head(1)
    best_per_crit.to_csv(TABLES_DIR / "q4_tree_criterion.csv", index=False)
    by_depth = (cv.groupby(["criterion", "max_depth_label"], sort=False)
                .agg(best_cv_f1_macro=("cv_f1_macro_mean", "max")).reset_index())
    by_depth.to_csv(TABLES_DIR / "q4_tree_criterion_by_depth.csv", index=False)
    plot_criterion(cv)

    crit = load_best_params()["best_params"]["tree"]["criterion"]
    X, y = get_partition("train")
    X_val, y_val = get_partition("val")
    p = Pipeline([("prep", build_preprocessor(scale=False)),
                  ("model", DecisionTreeClassifier(max_depth=3, criterion=crit, random_state=SEED))]).fit(X, y)
    prep, tree = p.named_steps["prep"], p.named_steps["model"]
    raw, names = original_column_map(prep)
    readable = readable_names(prep)

    rules = export_text(tree, feature_names=readable, class_names=["<=50K", ">50K"], show_weights=True,
                        decimals=3)
    (TABLES_DIR / "q4_tree_depth3_rules.txt").write_text(
        f"Depth-3 decision tree (criterion={crit}, fitted on the training partition, unscaled preprocessing)\n"
        "weights = [n(<=50K), n(>50K)] of training rows in the node\n"
        "One-hot features: '<= 0.5' means the category is absent, '> 0.5' that it is present.\n\n" + rules,
        encoding="utf-8")

    paths = leaf_paths(tree, raw, names, readable)
    Xt, Xvt = prep.transform(X), prep.transform(X_val)
    leaf_tr, leaf_val = tree.apply(Xt), tree.apply(Xvt)
    rows = []
    for leaf, conds in paths.items():
        mt, mv = leaf_tr == leaf, leaf_val == leaf
        p_leaf = tree.tree_.value[leaf][0]
        p_pos = p_leaf[1] / p_leaf.sum()
        rows.append({"leaf_id": int(leaf), "rule": " AND ".join(conds),
                     "n_train": int(mt.sum()), "n_train_le50K": int((y[mt] == 0).sum()),
                     "n_train_gt50K": int((y[mt] == 1).sum()), "train_share_gt50K": y[mt].mean(),
                     "predicted_class_at_0.5": ">50K" if p_pos >= 0.5 else "<=50K",
                     "n_val": int(mv.sum()), "val_share_gt50K": y_val[mv].mean() if mv.any() else np.nan,
                     "val_accuracy_in_leaf": (y_val[mv] == int(p_pos >= 0.5)).mean() if mv.any() else np.nan})
    leaves = pd.DataFrame(rows).sort_values("n_train", ascending=False)
    leaves.to_csv(TABLES_DIR / "q4_tree_depth3_leaves.csv", index=False)

    s = []
    for split, Xs, ys in (("train", Xt, y), ("validation", Xvt, y_val)):
        proba = tree.predict_proba(Xs)[:, 1]
        s.append({"split": split, "criterion": crit, "max_depth": 3, "n_leaves": tree.get_n_leaves(),
                  **summary_metrics(ys, (proba >= 0.5).astype(int), proba)})
    pd.DataFrame(s).to_csv(TABLES_DIR / "q4_tree_depth3_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, feature_names=readable, class_names=["<=50K", ">50K"], filled=True, rounded=True,
              impurity=True, proportion=False, fontsize=9, ax=ax)
    ax.set_title(f"Q4b depth-3 decision tree (criterion={crit}) – training partition; "
                 "value = [n(<=50K), n(>50K)]; one-hot '<= 0.5' = category absent", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "q4_tree_depth3.png", dpi=170)
    plt.close(fig)
    print(best_per_crit[["criterion", "max_depth", "min_samples_leaf", "ccp_alpha", "cv_f1_macro_mean",
                         "cv_f1_macro_std"]].to_string(index=False))
    print(leaves[["rule", "n_train", "train_share_gt50K", "predicted_class_at_0.5"]].to_string(index=False))


def plot_criterion(cv):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), sharey=True)
    specs = [("max_depth_label", "max_depth"), ("min_samples_leaf", "min_samples_leaf"), ("ccp_alpha", "ccp_alpha")]
    for ax, (col, label) in zip(axes, specs):
        for crit, c in CRIT_COLORS.items():
            d = cv[cv["criterion"] == crit].groupby(col, sort=False)["cv_f1_macro_mean"].max()
            if col == "max_depth_label":
                order = [o for o in ["4", "6", "8", "10", "12", "16", "None"] if o in d.index]
                d = d.loc[order]
            else:
                d = d.sort_index()
            ax.plot([str(v) for v in d.index], d.values, marker="o", color=c, linewidth=2, label=crit)
        ax.set(xlabel=label, ylabel="best CV macro-F1 over other parameters")
        ax.set_title(f"Criterion × {label}", loc="left", fontsize=10)
        style_axes(ax, grid_axis="both")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Q4b decision tree: gini vs entropy (log_loss is identical to entropy in scikit-learn)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "q4_tree_criterion.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
