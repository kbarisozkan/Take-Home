"""Q5d input - training and inference time of every candidate under one protocol, single core.

Usage (run while no other heavy job is running):
    python -m src.q5_timing

    training time   fit of an unfitted clone (same frozen hyperparameters, model n_jobs=1) on the full
                    training partition; the clone is discarded, the frozen model files are not touched
    inference time  median of 3 predict_proba calls of the frozen model (n_jobs=1) on all validation rows

Output
    results/tables/q5_timing.csv
"""
import os
import platform
import time

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.config import TABLES_DIR
from src.data import get_partition
from src.q5_common import CANDIDATES, MODEL_LABELS, TEST_LOG, load_candidate

N_INFER = 3


def main():
    if TEST_LOG.exists():
        print("The test set has already been evaluated: q5_timing.csv is frozen (hashed in "
              "q5_final_selection.json) and is not re-measured.")
        return
    X, y = get_partition("train")
    X_val, _ = get_partition("val")
    rows = []
    for m in CANDIDATES:
        frozen = load_candidate(m, n_jobs=1)
        est = clone(frozen)
        t0 = time.perf_counter()
        est.fit(X, y)
        fit_t = time.perf_counter() - t0
        times = []
        for _ in range(N_INFER):
            t0 = time.perf_counter()
            frozen.predict_proba(X_val)
            times.append(time.perf_counter() - t0)
        rows.append({"model": m, "label": MODEL_LABELS[m], "train_time_s": fit_t,
                     "val_inference_time_s": float(np.median(times)),
                     "val_inference_ms_per_1k_rows": float(np.median(times)) / len(X_val) * 1e6,
                     "n_train": len(X), "n_val": len(X_val), "n_jobs": 1, "inference_repeats": N_INFER,
                     "cpu": platform.processor(), "logical_cpus": os.cpu_count()})
        print(f"{m:12s} fit {fit_t:8.2f}s  inference {np.median(times):7.3f}s", flush=True)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "q5_timing.csv", index=False)


if __name__ == "__main__":
    main()
