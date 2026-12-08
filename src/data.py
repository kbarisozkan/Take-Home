"""Raw data download/loading and access to the fixed train/validation/test split.

Usage:
    python -m src.data          # download OpenML Adult v2 once and store it under data/raw/
"""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLS, DROP_FEATURES, NUMERIC_COLS, OPENML_CACHE, OPENML_ID,
    OPENML_NAME, OPENML_VERSION, POSITIVE_LABEL, RAW_CSV, RAW_DIR, RAW_META,
    SPLITS_JSON, TARGET_COL,
)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(force=False):
    """Fetch Adult (OpenML id 1590, version 2) and save it unchanged as CSV."""
    if RAW_CSV.exists() and not force:
        return RAW_CSV
    from sklearn.datasets import fetch_openml

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(
        name=OPENML_NAME, version=OPENML_VERSION, as_frame=True,
        data_home=str(OPENML_CACHE),
    )
    if int(bunch.details["id"]) != OPENML_ID:
        raise RuntimeError(f"Unexpected OpenML id {bunch.details['id']}")
    bunch.frame.to_csv(RAW_CSV, index=False)
    meta = {
        "source": "OpenML",
        "name": bunch.details.get("name"),
        "openml_id": int(bunch.details["id"]),
        "version": int(bunch.details["version"]),
        "url": f"https://www.openml.org/d/{bunch.details['id']}",
        "original_missing_marker": "'?' in UCI files; NaN in OpenML v2",
        "n_rows": int(bunch.frame.shape[0]),
        "n_cols": int(bunch.frame.shape[1]),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "csv_sha256": sha256_of(RAW_CSV),
    }
    RAW_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return RAW_CSV


def load_raw():
    """Raw frame with consistent dtypes (numeric -> int64, categorical -> object, NaN = missing)."""
    if not RAW_CSV.exists():
        download_raw()
    df = pd.read_csv(RAW_CSV)
    for c in NUMERIC_COLS:
        df[c] = df[c].astype("int64")
    for c in CATEGORICAL_COLS + [TARGET_COL]:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def feature_columns():
    num = [c for c in NUMERIC_COLS if c not in DROP_FEATURES]
    cat = [c for c in CATEGORICAL_COLS if c not in DROP_FEATURES]
    return num, cat


def get_X_y(df=None):
    """Model features (DROP_FEATURES removed) and binary target (1 = '>50K')."""
    if df is None:
        df = load_raw()
    num, cat = feature_columns()
    X = df[num + cat].copy()
    y = (df[TARGET_COL] == POSITIVE_LABEL).astype(int).to_numpy()
    return X, y


def load_splits():
    with open(SPLITS_JSON, encoding="utf-8") as f:
        s = json.load(f)
    if s["raw_csv_sha256"] != sha256_of(RAW_CSV):
        raise RuntimeError("Raw CSV changed since splits.json was written.")
    return {k: np.asarray(s["indices"][k], dtype=int) for k in ("train", "val", "test")}


def get_partition(name, df=None):
    """Return (X, y) for 'train' or 'val'. The test partition requires get_test_partition()."""
    if name == "test":
        raise PermissionError(
            "Test partition is locked until the final evaluation (Q5e); "
            "call get_test_partition(final_evaluation=True) there."
        )
    X, y = get_X_y(df)
    idx = load_splits()[name]
    return X.iloc[idx].reset_index(drop=True), y[idx]


def get_test_partition(final_evaluation=False, df=None):
    if not final_evaluation:
        raise PermissionError("Test partition is only for the single final evaluation.")
    X, y = get_X_y(df)
    idx = load_splits()["test"]
    return X.iloc[idx].reset_index(drop=True), y[idx]


if __name__ == "__main__":
    p = download_raw()
    print(f"Raw data at {p}")
    print(RAW_META.read_text(encoding="utf-8"))
