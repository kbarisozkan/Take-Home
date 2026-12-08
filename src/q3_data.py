"""Q3 data: California Housing download, fixed stratified split, fixed CV folds.

Usage:
    python -m src.q3_data      # download once, create data/splits_q3.json and the CV folds

Split
    target binned into Q3_STRAT_BINS quantile bins (used only as stratification labels);
    two-stage train_test_split with seed 42: 20 % test, then 25 % of the remainder as validation.
CV
    KFold(5, shuffle=True, random_state=42) on the training partition (regression target).
The test partition is locked: get_q3_partition("test") raises; only src.q3_final_test reads it.
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from src.config import (
    CV_FOLDS, Q3_CV_FOLDS_JSON, Q3_FEATURES, Q3_RAW_CSV, Q3_RAW_META, Q3_SKLEARN_CACHE,
    Q3_SPLITS_JSON, Q3_STRAT_BINS, Q3_TARGET, RAW_DIR, SEED, SPLIT_FRACTIONS,
)
from src.data import sha256_of

PARTS = ("train", "val", "test")


def download_q3_raw(force=False):
    if Q3_RAW_CSV.exists() and not force:
        return Q3_RAW_CSV
    from sklearn.datasets import fetch_california_housing

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    b = fetch_california_housing(as_frame=True, data_home=str(Q3_SKLEARN_CACHE))
    b.frame.to_csv(Q3_RAW_CSV, index=False)
    Q3_RAW_META.write_text(json.dumps({
        "source": "sklearn.datasets.fetch_california_housing (StatLib, 1990 U.S. census block groups)",
        "n_rows": int(b.frame.shape[0]), "n_cols": int(b.frame.shape[1]),
        "target": Q3_TARGET, "target_unit": "100,000 USD",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "csv_sha256": sha256_of(Q3_RAW_CSV),
    }, indent=2), encoding="utf-8")
    return Q3_RAW_CSV


def load_q3_raw():
    if not Q3_RAW_CSV.exists():
        download_q3_raw()
    return pd.read_csv(Q3_RAW_CSV)


def strat_labels(y):
    return pd.qcut(y, q=Q3_STRAT_BINS, labels=False, duplicates="drop").to_numpy()


def make_q3_split():
    df = load_q3_raw()
    y = df[Q3_TARGET]
    bins = strat_labels(y)
    _, frac_val, frac_test = SPLIT_FRACTIONS
    idx = np.arange(len(df))
    idx_trval, idx_test = train_test_split(idx, test_size=frac_test, random_state=SEED, stratify=bins)
    idx_train, idx_val = train_test_split(idx_trval, test_size=frac_val / (1 - frac_test),
                                          random_state=SEED, stratify=bins[idx_trval])
    parts = {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}
    assert len(set(np.concatenate(list(parts.values())))) == len(df)
    payload = {
        "dataset": "California Housing (sklearn)", "raw_csv": "data/raw/california_housing.csv",
        "raw_csv_sha256": sha256_of(Q3_RAW_CSV), "target": Q3_TARGET, "seed": SEED,
        "method": (f"stratified on {Q3_STRAT_BINS} target quantile bins (pd.qcut on all rows, labels only); "
                   "two-stage train_test_split: 20% test, then 25% of remainder as validation"),
        "sizes": {k: int(len(v)) for k, v in parts.items()},
        "index_semantics": "0-based row positions in the raw CSV",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indices": {k: v.tolist() for k, v in parts.items()},
    }
    if Q3_SPLITS_JSON.exists():
        old = json.loads(Q3_SPLITS_JSON.read_text(encoding="utf-8"))
        if old["indices"] != payload["indices"] or old["raw_csv_sha256"] != payload["raw_csv_sha256"]:
            raise RuntimeError("Re-created Q3 split differs from data/splits_q3.json; refusing to overwrite.")
        print("data/splits_q3.json already exists and is identical; kept unchanged.")
    else:
        Q3_SPLITS_JSON.write_text(json.dumps(payload), encoding="utf-8")
    return parts


def load_q3_splits():
    s = json.loads(Q3_SPLITS_JSON.read_text(encoding="utf-8"))
    if s["raw_csv_sha256"] != sha256_of(Q3_RAW_CSV):
        raise RuntimeError("Q3 raw CSV changed since splits_q3.json was written.")
    return {k: np.asarray(s["indices"][k], dtype=int) for k in PARTS}


def _xy(df, idx):
    d = df.iloc[idx].reset_index(drop=True)
    return d[Q3_FEATURES], d[Q3_TARGET].to_numpy()


def get_q3_partition(name):
    """(X, y) for 'train' or 'val'. The test partition requires get_q3_test_partition()."""
    if name == "test":
        raise PermissionError("Q3 test partition is locked; only src.q3_final_test may read it.")
    return _xy(load_q3_raw(), load_q3_splits()[name])


def get_q3_test_partition(final_evaluation=False):
    if not final_evaluation:
        raise PermissionError("Q3 test partition is only for the single final evaluation.")
    return _xy(load_q3_raw(), load_q3_splits()["test"])


def get_q3_folds(y_train):
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y_train))))
    fold_id = np.empty(len(y_train), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    if Q3_CV_FOLDS_JSON.exists():
        if json.loads(Q3_CV_FOLDS_JSON.read_text(encoding="utf-8"))["fold_id"] != fold_id.tolist():
            raise RuntimeError("Regenerated Q3 CV folds differ from data/cv_folds_q3_train.json")
    else:
        Q3_CV_FOLDS_JSON.write_text(json.dumps({
            "method": f"KFold(n_splits={CV_FOLDS}, shuffle=True, random_state={SEED})",
            "applies_to": "Q3 training rows in the order of splits_q3.json['indices']['train']",
            "fold_id": fold_id.tolist()}), encoding="utf-8")
    return folds


def main():
    download_q3_raw()
    parts = make_q3_split()
    df = load_q3_raw()
    _, y_tr = get_q3_partition("train")
    get_q3_folds(y_tr)
    print({k: len(v) for k, v in parts.items()})
    print(df[Q3_TARGET].iloc[parts["train"]].describe())


if __name__ == "__main__":
    main()
