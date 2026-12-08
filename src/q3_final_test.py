"""Q3 final evaluation - every frozen Q3 model is scored on the locked test partition ONCE.

Usage (after src.run_q3; run a single time):
    python -m src.q3_final_test

Safeguards
    * reads results/models/q3_final_config.json; refuses to run if any model file or the split file
      differs (SHA-256) from what was frozen
    * refuses to run again if results/tables/q3_test_metrics.csv already exists (an earlier final
      evaluation); nothing is re-tuned or re-selected here
    * models are used exactly as frozen (trained on the training partition only)

Outputs
    results/tables/q3_test_metrics.csv
    results/models/q3_test_evaluation_log.json
"""
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from src.config import Q3_SPLITS_JSON, Q3_TARGET_UNIT, ROOT, TABLES_DIR
from src.data import sha256_of
from src.q3_common import FINAL_CONFIG, MODEL_LABELS, MODEL_ORDER, MODELS_DIR, load_final_config, load_model, regression_metrics
from src.q3_data import get_q3_test_partition

OUT = TABLES_DIR / "q3_test_metrics.csv"
LOG = MODELS_DIR / "q3_test_evaluation_log.json"


def main():
    if OUT.exists():
        sys.exit(f"{OUT.name} already exists: the Q3 test set has been evaluated once. Not running again.")
    cfg = load_final_config()
    if sha256_of(Q3_SPLITS_JSON) != cfg["splits_sha256"]:
        sys.exit("splits_q3.json changed after freezing; aborting.")
    for name, m in cfg["models"].items():
        if sha256_of(ROOT / m["file"]) != m["file_sha256"]:
            sys.exit(f"Model file for {name} changed after freezing; aborting.")

    X_te, y_te = get_q3_test_partition(final_evaluation=True)
    rows = []
    for name in MODEL_ORDER:
        m = regression_metrics(y_te, load_model(name).predict(X_te))
        rows.append({"model": name, "label": MODEL_LABELS[name],
                     "frozen_params": json.dumps(cfg["models"][name]["params"]),
                     "cv_rmse_mean_at_freeze": cfg["models"][name]["cv_rmse_mean"],
                     **{f"test_{k}": v for k, v in m.items()},
                     "selected_by_cv_rule": name == cfg["selected_model"], "unit_mae_rmse": Q3_TARGET_UNIT})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT, index=False)
    LOG.write_text(json.dumps({
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_test": int(len(y_te)), "final_config_sha256": sha256_of(FINAL_CONFIG),
        "selected_model": cfg["selected_model"], "selection_rule": cfg["selection_rule"],
        "note": "single evaluation of frozen models; no tuning or selection after this step",
    }, indent=2), encoding="utf-8")
    print(tab[["model", "test_mae", "test_rmse", "test_r2", "selected_by_cv_rule"]].to_string(index=False))


if __name__ == "__main__":
    main()
