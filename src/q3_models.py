"""Q3b/Q3d/Q3e - fit and tune the regression models, report train / CV / validation metrics,
and freeze the configurations.

Usage (after src.q3_data):
    python -m src.q3_models

Protocol
    data       Q3 training partition (data/splits_q3.json)
    CV         fixed KFold(5, shuffle=True, random_state=42) folds (data/cv_folds_q3_train.json),
               identical for every model
    tuning     GridSearchCV, selection metric = mean CV RMSE; Ridge/Lasso alpha (Q3d),
               Decision Tree and Random Forest structure parameters
    scaling    StandardScaler inside the pipeline of every linear model (OLS, Ridge, Lasso)
    final      every model refit on the full training partition with its best configuration
    selection  model with the lowest mean CV RMSE (validation not used for the choice)
Units: MAE and RMSE in 100k USD (target MedHouseVal).

Outputs
    results/tables/q3_grids.csv
    results/tables/q3_cv_results_<model>.csv
    results/tables/q3_metrics.csv                train / CV (mean, std) / validation MAE, RMSE, R2
    results/tables/q3_cv_folds_best.csv          per-fold scores of each finalized configuration
    results/predictions/q3_val_predictions.csv
    results/models/q3_<model>.joblib
    results/models/q3_final_config.json          frozen configurations + selection rule
"""
import hashlib
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import Q3_SPLITS_JSON, Q3_TARGET_UNIT, SEED, TABLES_DIR
from src.data import sha256_of
from src.q3_common import (
    FINAL_CONFIG, MODEL_LABELS, MODEL_ORDER, MODELS_DIR, N_JOBS, PRED_DIR, model_path,
    regression_metrics,
)
from src.q3_data import get_q3_folds, get_q3_partition, load_q3_splits

RIDGE_ALPHAS = np.logspace(-3, 5, 33)
LASSO_ALPHAS = np.logspace(-5, 1, 31)
TREE_GRID = {"model__max_depth": [4, 6, 8, 10, 12, 15, 20, None],
             "model__min_samples_leaf": [1, 5, 10, 20, 50, 100]}
FOREST_GRID = {"model__max_depth": [10, 20, None], "model__max_features": [0.2, 0.33, 0.5, 1.0],
               "model__min_samples_leaf": [1, 3, 10]}
FOREST_N_ESTIMATORS = 200
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def searches():
    return {
        "dummy": (Pipeline([("model", DummyRegressor(strategy="mean"))]), [{}]),
        "ols": (scaled(LinearRegression()), [{}]),
        "ridge": (scaled(Ridge()), [{"model__alpha": RIDGE_ALPHAS}]),
        "lasso": (scaled(Lasso(max_iter=100_000, tol=1e-6)), [{"model__alpha": LASSO_ALPHAS}]),
        "tree": (Pipeline([("model", DecisionTreeRegressor(random_state=SEED))]), [TREE_GRID]),
        "forest": (Pipeline([("model", RandomForestRegressor(n_estimators=FOREST_N_ESTIMATORS,
                                                             random_state=SEED, n_jobs=1))]),
                   [FOREST_GRID]),
    }


def grid_table():
    rows = [("dummy", "strategy", "mean (fixed)"),
            ("ols", "pipeline", "StandardScaler -> LinearRegression (no hyperparameters)"),
            ("ridge", "alpha", [float(f"{a:.4g}") for a in RIDGE_ALPHAS]),
            ("ridge", "pipeline", "StandardScaler -> Ridge"),
            ("lasso", "alpha", [float(f"{a:.4g}") for a in LASSO_ALPHAS]),
            ("lasso", "pipeline", "StandardScaler -> Lasso(max_iter=100000, tol=1e-6)"),
            ("tree", "max_depth", TREE_GRID["model__max_depth"]),
            ("tree", "min_samples_leaf", TREE_GRID["model__min_samples_leaf"]),
            ("tree", "fixed", f"random_state={SEED}, criterion=squared_error, no scaling"),
            ("forest", "max_depth", FOREST_GRID["model__max_depth"]),
            ("forest", "max_features", FOREST_GRID["model__max_features"]),
            ("forest", "min_samples_leaf", FOREST_GRID["model__min_samples_leaf"]),
            ("forest", "fixed", f"n_estimators={FOREST_N_ESTIMATORS}, random_state={SEED}, no scaling")]
    return pd.DataFrame([{"model": m, "parameter": p, "values": v if isinstance(v, str) else json.dumps(v)}
                         for m, p, v in rows])


def clean_params(params):
    return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def main():
    for d in (TABLES_DIR, MODELS_DIR, PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr = get_q3_partition("train")
    X_val, y_val = get_q3_partition("val")
    folds = get_q3_folds(y_tr)
    grid_table().to_csv(TABLES_DIR / "q3_grids.csv", index=False)
    # After the single test evaluation the frozen model files and config must stay untouched.
    test_done = (TABLES_DIR / "q3_test_metrics.csv").exists() and FINAL_CONFIG.exists()

    rows, fold_rows, configs = [], [], {}
    val_pred = pd.DataFrame({"val_row": np.arange(len(y_val)), "raw_index": load_q3_splits()["val"],
                             "y_true": y_val})
    for name in MODEL_ORDER:
        pipe, grid = searches()[name]
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit="rmse", cv=folds, n_jobs=N_JOBS,
                          error_score="raise")
        t0 = time.perf_counter()
        gs.fit(X_tr, y_tr)
        wall = time.perf_counter() - t0
        cvr = gs.cv_results_
        tab = pd.DataFrame([clean_params(p) for p in cvr["params"]])
        tab.insert(0, "model", name)
        for m in SCORING:
            sign = 1 if m == "r2" else -1
            tab[f"cv_{m}_mean"] = sign * cvr[f"mean_test_{m}"]
            tab[f"cv_{m}_std"] = cvr[f"std_test_{m}"]
        tab["rank_rmse"] = cvr["rank_test_rmse"]
        tab["mean_fit_time_s"] = cvr["mean_fit_time"]
        tab.sort_values("rank_rmse", kind="stable").to_csv(TABLES_DIR / f"q3_cv_results_{name}.csv",
                                                           index=False)

        best = gs.best_estimator_
        if not test_done:
            joblib.dump(best, model_path(name))
        i = gs.best_index_
        for k in range(len(folds)):
            fold_rows.append({"model": name, "fold": k,
                              "rmse": -cvr[f"split{k}_test_rmse"][i], "mae": -cvr[f"split{k}_test_mae"][i],
                              "r2": cvr[f"split{k}_test_r2"][i]})
        t1 = time.perf_counter()
        p_val = best.predict(X_val)
        infer = time.perf_counter() - t1
        val_pred[f"{name}_pred"] = p_val
        tr_m = regression_metrics(y_tr, best.predict(X_tr))
        va_m = regression_metrics(y_val, p_val)
        bp = clean_params(gs.best_params_)
        row = {"model": name, "label": MODEL_LABELS[name], "best_params": json.dumps(bp),
               "unit_mae_rmse": Q3_TARGET_UNIT, "n_candidates": len(cvr["params"])}
        row.update({f"train_{k}": v for k, v in tr_m.items()})
        for m in ("mae", "rmse", "r2"):
            sign = 1 if m == "r2" else -1
            row[f"cv_{m}_mean"] = sign * cvr[f"mean_test_{m}"][i]
            row[f"cv_{m}_std"] = cvr[f"std_test_{m}"][i]
        row.update({f"val_{k}": v for k, v in va_m.items()})
        row.update({"tuning_wall_time_s": wall, "refit_time_s": gs.refit_time_,
                    "val_inference_time_s": infer})
        rows.append(row)
        configs[name] = {"params": bp, "estimator": repr(best), "file": f"results/models/q3_{name}.joblib",
                         "file_sha256": sha256_of(model_path(name)), "cv_rmse_mean": row["cv_rmse_mean"]}
        print(f"{name:7s} {bp}  CV RMSE {row['cv_rmse_mean']:.4f}  val RMSE {va_m['rmse']:.4f}  {wall:.1f}s")

    metrics = pd.DataFrame(rows)
    selected = metrics.loc[metrics["cv_rmse_mean"].idxmin(), "model"]
    metrics["selected"] = metrics["model"] == selected
    metrics.to_csv(TABLES_DIR / "q3_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(TABLES_DIR / "q3_cv_folds_best.csv", index=False)
    val_pred.to_csv(PRED_DIR / "q3_val_predictions.csv", index=False)

    if test_done:
        # Test already evaluated: never re-freeze; only confirm the rerun reproduces the frozen choice.
        frozen = json.loads(FINAL_CONFIG.read_text(encoding="utf-8"))
        same = frozen["selected_model"] == selected and all(
            frozen["models"][n]["params"] == configs[n]["params"] for n in MODEL_ORDER)
        if not same:
            raise RuntimeError("Rerun differs from the frozen Q3 configuration evaluated on test.")
        print("Q3 test already evaluated; rerun matches the frozen configuration, which is kept unchanged.")
        return
    FINAL_CONFIG.write_text(json.dumps({
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "California Housing", "target": "MedHouseVal", "unit": Q3_TARGET_UNIT,
        "splits_file": "data/splits_q3.json", "splits_sha256": sha256_of(Q3_SPLITS_JSON),
        "cv": "KFold(n_splits=5, shuffle=True, random_state=42) on the training partition",
        "selection_rule": "lowest mean CV RMSE on the training partition (validation not used)",
        "selected_model": selected,
        "training_data_of_frozen_models": "training partition only (no refit on train+validation)",
        "models": configs,
    }, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(metrics[["model", "train_rmse", "cv_rmse_mean", "cv_rmse_std", "val_mae", "val_rmse",
                   "val_r2"]].to_string(index=False))
    print("selected:", selected)


if __name__ == "__main__":
    main()
