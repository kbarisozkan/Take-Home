"""Q1b - fixed stratified 60/20/20 split and stratified-vs-random comparison.

Usage:
    python -m src.q1_split

Outputs
    data/splits.json                              fixed row indices (positions in the raw CSV)
    results/tables/q1_split_sizes.csv             exact partition sizes and class counts
    results/tables/q1_split_overlap.csv           exact-duplicate feature rows shared across partitions
    results/tables/q1_split_comparison_per_seed.csv
    results/tables/q1_split_comparison.csv        |class-proportion deviation| summary
    results/figures/q1_split_comparison.png
"""
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    FIGURES_DIR, POSITIVE_LABEL, RAW_CSV, SEED, SPLIT_FRACTIONS, SPLITS_JSON,
    TABLES_DIR, TARGET_COL,
)
from src.data import get_X_y, load_raw, sha256_of
from src.plotting import COLORS, style_axes

COMPARISON_SEEDS = list(range(100))
SAMPLE_SIZES = [500, 2000, None]  # None = full dataset
PARTITIONS = ("train", "val", "test")


def split_60_20_20(n, y, seed, stratify):
    """Two-stage split: (train+val) / test, then train / val. Returns dict of index arrays."""
    _, frac_val, frac_test = SPLIT_FRACTIONS
    idx = np.arange(n)
    idx_trval, idx_test = train_test_split(
        idx, test_size=frac_test, random_state=seed, stratify=y if stratify else None)
    val_share = frac_val / (1.0 - frac_test)  # 0.25 of the remaining 80 %
    idx_train, idx_val = train_test_split(
        idx_trval, test_size=val_share, random_state=seed,
        stratify=y[idx_trval] if stratify else None)
    return {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}


def make_fixed_split(y):
    parts = split_60_20_20(len(y), y, SEED, stratify=True)
    assert sum(len(v) for v in parts.values()) == len(y)
    assert len(set(parts["train"]) | set(parts["val"]) | set(parts["test"])) == len(y)
    p_full = y.mean()
    rows = [{"partition": "full", "n": len(y), "fraction_of_total": 1.0,
             "n_pos_gt50K": int(y.sum()), "n_neg_le50K": int(len(y) - y.sum()),
             "pos_rate": p_full, "abs_dev_from_full_pp": 0.0}]
    for k in PARTITIONS:
        yk = y[parts[k]]
        rows.append({"partition": k, "n": len(yk), "fraction_of_total": len(yk) / len(y),
                     "n_pos_gt50K": int(yk.sum()), "n_neg_le50K": int(len(yk) - yk.sum()),
                     "pos_rate": yk.mean(), "abs_dev_from_full_pp": abs(yk.mean() - p_full) * 100})
    sizes = pd.DataFrame(rows)

    payload = {
        "dataset": "OpenML adult v2 (id 1590)",
        "raw_csv": RAW_CSV.relative_to(SPLITS_JSON.parents[1]).as_posix(),
        "raw_csv_sha256": sha256_of(RAW_CSV),
        "target": TARGET_COL, "positive_label": POSITIVE_LABEL,
        "method": "stratified two-stage train_test_split: 20% test, then 25% of remainder as validation",
        "seed": SEED,
        "fractions": dict(zip(PARTITIONS, SPLIT_FRACTIONS)),
        "sizes": {k: int(len(v)) for k, v in parts.items()},
        "index_semantics": "0-based row positions in the raw CSV (header excluded)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indices": {k: v.tolist() for k, v in parts.items()},
    }
    if SPLITS_JSON.exists():
        old = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
        if old["indices"] != payload["indices"] or old["raw_csv_sha256"] != payload["raw_csv_sha256"]:
            raise RuntimeError("Re-created split differs from data/splits.json; refusing to overwrite.")
        print("data/splits.json already exists and is identical; kept unchanged.")
    else:
        SPLITS_JSON.write_text(json.dumps(payload), encoding="utf-8")
    return parts, sizes


def overlap_table(X, parts):
    """Rows of val/test whose model-feature vector also appears in train (no labels used)."""
    key = pd.util.hash_pandas_object(X.astype(str), index=False).to_numpy()
    train_keys = set(key[parts["train"]])
    val_keys = set(key[parts["val"]])
    rows = []
    for k, ref in (("val", train_keys), ("test", train_keys)):
        hits = int(np.isin(key[parts[k]], list(ref)).sum())
        rows.append({"partition": k, "compared_with": "train", "n_rows": len(parts[k]),
                     "rows_with_identical_feature_vector": hits,
                     "pct": hits / len(parts[k]) * 100})
    hits = int(np.isin(key[parts["test"]], list(val_keys)).sum())
    rows.append({"partition": "test", "compared_with": "val", "n_rows": len(parts["test"]),
                 "rows_with_identical_feature_vector": hits, "pct": hits / len(parts["test"]) * 100})
    return pd.DataFrame(rows)


def compare_sampling(y):
    rows = []
    for size in SAMPLE_SIZES:
        for seed in COMPARISON_SEEDS:
            if size is None:
                sub = np.arange(len(y))
            else:  # subsample drawn independently of the split seed under test
                sub = np.random.default_rng(10_000 + seed).choice(len(y), size=size, replace=False)
            ys = y[sub]
            p_ref = ys.mean()
            for method, strat in (("stratified", True), ("random", False)):
                parts = split_60_20_20(len(ys), ys, seed, stratify=strat)
                for k in PARTITIONS:
                    yk = ys[parts[k]]
                    rows.append({"sample_size": len(ys), "seed": seed, "method": method,
                                 "partition": k, "n": len(yk), "n_pos": int(yk.sum()),
                                 "pos_rate": yk.mean(), "ref_pos_rate": p_ref,
                                 "abs_dev_pp": abs(yk.mean() - p_ref) * 100})
    per_seed = pd.DataFrame(rows)
    summary = (per_seed.groupby(["sample_size", "method", "partition"], sort=False)["abs_dev_pp"]
               .agg(mean_abs_dev_pp="mean", std_abs_dev_pp="std", median_abs_dev_pp="median",
                    p95_abs_dev_pp=lambda s: s.quantile(0.95), max_abs_dev_pp="max")
               .reset_index())
    summary.insert(3, "n_seeds", len(COMPARISON_SEEDS))
    return per_seed, summary


def plot_comparison(per_seed):
    sizes = sorted(per_seed["sample_size"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 4.0), sharey=False)
    for ax, size in zip(axes, sizes):
        d = per_seed[per_seed["sample_size"] == size]
        pos = 0
        ticks, labels = [], []
        for k in PARTITIONS:
            for j, method in enumerate(("stratified", "random")):
                vals = d[(d["partition"] == k) & (d["method"] == method)]["abs_dev_pp"]
                bp = ax.boxplot(vals, positions=[pos + j * 0.8], widths=0.6, patch_artist=True,
                                showfliers=True, flierprops={"markersize": 3, "alpha": 0.5})
                c = COLORS["valid"] if method == "stratified" else COLORS["alt"]
                for b in bp["boxes"]:
                    b.set(facecolor=c, edgecolor=c, alpha=0.75)
                for part in ("whiskers", "caps", "medians"):
                    for line in bp[part]:
                        line.set(color=COLORS["text"], linewidth=1)
            ticks.append(pos + 0.4)
            labels.append(k)
            pos += 2.4
        ax.set_xticks(ticks, labels)
        ax.set_title(f"n = {size:,}", fontsize=10)
        ax.set_ylabel("|partition >50K rate − overall| (pp)")
        style_axes(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["valid"], alpha=0.75),
               plt.Rectangle((0, 0), 1, 1, color=COLORS["alt"], alpha=0.75)]
    fig.legend(handles, ["stratified", "random"], loc="upper right", bbox_to_anchor=(0.985, 0.99), frameon=False, ncol=2)
    fig.suptitle(f"Class-proportion deviation of 60/20/20 splits over {len(COMPARISON_SEEDS)} seeds",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIGURES_DIR / "q1_split_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    X, y = get_X_y(df)
    parts, sizes = make_fixed_split(y)
    sizes.to_csv(TABLES_DIR / "q1_split_sizes.csv", index=False)
    overlap_table(X, parts).to_csv(TABLES_DIR / "q1_split_overlap.csv", index=False)
    per_seed, summary = compare_sampling(y)
    per_seed.to_csv(TABLES_DIR / "q1_split_comparison_per_seed.csv", index=False)
    summary.to_csv(TABLES_DIR / "q1_split_comparison.csv", index=False)
    plot_comparison(per_seed)
    print(sizes.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
