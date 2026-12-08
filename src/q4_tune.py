"""Q4a-d tuning of Decision Tree, Random Forest, AdaBoost and Gradient Boosting on Adult.

Usage:
    python -m src.q4_tune

Protocol (identical for every model)
    data        training partition (data/splits.json), unscaled preprocessing
                (build_preprocessor(scale=False): median impute; 'Missing' + one-hot)
    CV          fixed folds of data/cv_folds_train.json (StratifiedKFold(5, seed 42))
    selection   mean CV macro-F1 with the decision rule P(>50K) >= 0.5
    final       best configuration refit on the full training partition

Boosting: for each learning rate and fold, one model with the largest n_estimators is fitted
and staged_predict_proba gives the held-out score after every stage. Because stages are added
sequentially with a fixed random_state, the first n stages equal a separate fit with
n_estimators=n; this is checked by refitting one configuration per model
(results/tables/q4_staged_equivalence_check.csv).

Outputs
    results/tables/q4_grids.csv, q4_cv_results_<model>.csv, q4_best_params.csv,
    q4_grid_edges.csv, q4_boosting_cv_curves.csv, q4_staged_equivalence_check.csv
    results/models/q4_<model>.joblib, q4_best_params.json
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED, TABLES_DIR
from src.cv import get_train_folds
from src.data import get_partition
from src.metrics import THRESHOLD_SCORERS
from src.preprocessing import build_preprocessor
from src.q4_common import MODEL_LABELS, MODELS_DIR, N_JOBS, THRESHOLD, TREE_MODELS, model_path

TREE_GRID = {"criterion": ["gini", "entropy"],
             "max_depth": [4, 6, 8, 10, 12, 16, None],
             "min_samples_leaf": [1, 5, 20, 50, 100],
             "ccp_alpha": [0.0, 1e-4, 3e-4, 1e-3]}
FOREST_N_ESTIMATORS = 200
FOREST_GRID = {"max_depth": [12, 20, None], "max_features": ["sqrt", 0.2, 0.4],
               "min_samples_leaf": [1, 5, 10, 20]}
ADA_GRID = {"learning_rate": [0.5, 1.0, 1.5, 2.0], "n_estimators": [50, 100, 200, 400, 800, 1600, 3200]}
GB_GRID = {"learning_rate": [0.05, 0.1, 0.2, 0.5], "n_estimators": [50, 100, 200, 400, 800, 1600]}
GB_FIXED = {"max_depth": 3, "subsample": 1.0}
ADA_FIXED = {"estimator": "DecisionTreeClassifier(max_depth=1) (stump)"}
NATURAL_BOUNDARY = {("tree", "min_samples_leaf", 1), ("tree", "ccp_alpha", 0.0), ("tree", "max_depth", None),
                    ("forest", "max_depth", None), ("forest", "min_samples_leaf", 1)}


def pipe(model):
    return Pipeline([("prep", build_preprocessor(scale=False)), ("model", model)])


def make_boost(name, lr, n):
    if name == "adaboost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=n,
                                  learning_rate=lr, random_state=SEED)
    return GradientBoostingClassifier(n_estimators=n, learning_rate=lr, random_state=SEED, **GB_FIXED)


def grid_search(name, model, grid, X, y, folds):
    gs = GridSearchCV(pipe(model), {f"model__{k}": v for k, v in grid.items()}, scoring=THRESHOLD_SCORERS,
                      refit="f1_macro", cv=folds, n_jobs=N_JOBS, error_score="raise")
    t0 = time.perf_counter()
    gs.fit(X, y)
    wall = time.perf_counter() - t0
    cvr = gs.cv_results_
    tab = pd.DataFrame([{k.replace("model__", ""): v for k, v in p.items()} for p in cvr["params"]])
    tab.insert(0, "model", name)
    for m in THRESHOLD_SCORERS:
        tab[f"cv_{m}_mean"] = cvr[f"mean_test_{m}"]
        tab[f"cv_{m}_std"] = cvr[f"std_test_{m}"]
    tab["rank_f1_macro"] = cvr["rank_test_f1_macro"]
    tab["mean_fit_time_s"] = cvr["mean_fit_time"]
    best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    i = gs.best_index_
    summary = {"cv_f1_macro_mean": cvr["mean_test_f1_macro"][i], "cv_f1_macro_std": cvr["std_test_f1_macro"][i],
               "cv_accuracy_mean": cvr["mean_test_accuracy"][i], "cv_accuracy_std": cvr["std_test_accuracy"][i],
               "n_candidates": len(cvr["params"]), "tuning_wall_time_s": wall}
    return gs.best_estimator_, best, tab.sort_values("rank_f1_macro", kind="stable"), summary


def _staged_fold(name, lr, n_max, X, y, tr, te, k):
    p = pipe(make_boost(name, lr, n_max)).fit(X.iloc[tr], y[tr])
    Xt = p.named_steps["prep"].transform(X.iloc[te])
    f1s, accs = [], []
    for proba in p.named_steps["model"].staged_predict_proba(Xt):
        pred = (proba[:, 1] >= THRESHOLD).astype(int)
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
        accs.append(accuracy_score(y[te], pred))
    return lr, k, np.array(f1s), np.array(accs)


def staged_search(name, grid, X, y, folds):
    n_max = max(grid["n_estimators"])
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        res = Parallel(n_jobs=N_JOBS)(delayed(_staged_fold)(name, lr, n_max, X, y, tr, te, k)
                                      for lr in grid["learning_rate"] for k, (tr, te) in enumerate(folds))
    wall = time.perf_counter() - t0
    curves, rows = [], []
    for lr in grid["learning_rate"]:
        f1 = np.vstack([r[2] for r in res if r[0] == lr])
        acc = np.vstack([r[3] for r in res if r[0] == lr])
        n = np.arange(1, f1.shape[1] + 1)
        curves.append(pd.DataFrame({"model": name, "learning_rate": lr, "n_estimators": n,
                                    "cv_f1_macro_mean": f1.mean(0), "cv_f1_macro_std": f1.std(0),
                                    "cv_accuracy_mean": acc.mean(0)}))
        for ne in grid["n_estimators"]:
            rows.append({"model": name, "learning_rate": lr, "n_estimators": ne,
                         "cv_f1_macro_mean": f1[:, ne - 1].mean(), "cv_f1_macro_std": f1[:, ne - 1].std(),
                         "cv_accuracy_mean": acc[:, ne - 1].mean(), "cv_accuracy_std": acc[:, ne - 1].std()})
    tab = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=False, kind="stable")
    tab["rank_f1_macro"] = np.arange(1, len(tab) + 1)
    b = tab.iloc[0]
    best = {"learning_rate": float(b["learning_rate"]), "n_estimators": int(b["n_estimators"])}
    t1 = time.perf_counter()
    final = pipe(make_boost(name, best["learning_rate"], best["n_estimators"])).fit(X, y)
    summary = {"cv_f1_macro_mean": b["cv_f1_macro_mean"], "cv_f1_macro_std": b["cv_f1_macro_std"],
               "cv_accuracy_mean": b["cv_accuracy_mean"], "cv_accuracy_std": b["cv_accuracy_std"],
               "n_candidates": len(tab), "tuning_wall_time_s": wall, "refit_time_s": time.perf_counter() - t1}
    return final, best, tab, pd.concat(curves), summary


def equivalence_check(name, grid, X, y, folds):
    lr, n = grid["learning_rate"][0], grid["n_estimators"][1]
    tr, te = folds[0]
    staged = pipe(make_boost(name, lr, max(grid["n_estimators"]))).fit(X.iloc[tr], y[tr])
    Xt = staged.named_steps["prep"].transform(X.iloc[te])
    for k, p in enumerate(staged.named_steps["model"].staged_predict_proba(Xt), start=1):
        if k == n:
            p_staged = p[:, 1]
            break
    p_sep = pipe(make_boost(name, lr, n)).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return {"model": name, "learning_rate": lr, "n_estimators": n, "fold": 0,
            "max_abs_proba_diff": float(np.abs(p_staged - p_sep).max()),
            "identical_predictions_at_0.5": bool(((p_staged >= 0.5) == (p_sep >= 0.5)).all())}


PLATEAU_TOL = 0.001  # CV macro-F1 gain over the last quarter of stages below which n_estimators has plateaued


def plateau_gain(curves, name, lr, n_max):
    """CV macro-F1 gain from 0.75*n_max to n_max on the staged curve of the selected learning rate."""
    d = curves[(curves["model"] == name) & np.isclose(curves["learning_rate"], lr)].set_index("n_estimators")
    d = d["cv_f1_macro_mean"]
    return float(d.loc[n_max] - d.loc[int(0.75 * n_max)])


def edge_rows(name, grid, best, curves=None):
    rows = []
    for p, vals in grid.items():
        if len(vals) < 2:
            continue
        v = best[p]
        categorical = p == "criterion"  # unordered: every option is tested, no edge
        at_edge = (not categorical) and (v == vals[0] or v == vals[-1])
        natural = (name, p, v) in NATURAL_BOUNDARY
        gain = np.nan
        if at_edge and p == "n_estimators" and v == vals[-1] and curves is not None:
            gain = plateau_gain(curves, name, best["learning_rate"], v)
        plateau = bool(gain < PLATEAU_TOL) if np.isfinite(gain) else False
        rows.append({"model": name, "parameter": p, "grid": json.dumps(vals), "best": json.dumps(v),
                     "categorical": categorical, "at_grid_edge": at_edge, "natural_boundary": natural,
                     "cv_gain_last_quarter_of_stages": gain, "plateau_below_tol": plateau,
                     "needs_extension": at_edge and not natural and not plateau})
    return rows


def _merge(path, new, key="model"):
    """Replace the rows of re-tuned models in an existing table (used with --models)."""
    if path.exists() and len(new):
        old = pd.read_csv(path)
        new = pd.concat([old[~old[key].isin(new[key].unique())], new], ignore_index=True)
    return new


def main(models=None):
    models = TREE_MODELS if models is None else models
    partial = set(models) != set(TREE_MODELS)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = get_partition("train")
    folds = get_train_folds(y)

    grids = {"tree": TREE_GRID, "forest": FOREST_GRID, "adaboost": ADA_GRID, "gboost": GB_GRID}
    pd.DataFrame([{"model": m, "parameter": p, "values": json.dumps(v)} for m, g in grids.items()
                  for p, v in g.items()] +
                 [{"model": "tree", "parameter": "fixed", "values": f"random_state={SEED}; log_loss = entropy in scikit-learn"},
                  {"model": "forest", "parameter": "fixed",
                   "values": f"n_estimators={FOREST_N_ESTIMATORS}, bootstrap=True, random_state={SEED}"},
                  {"model": "adaboost", "parameter": "fixed", "values": f"{ADA_FIXED['estimator']}, random_state={SEED}"},
                  {"model": "gboost", "parameter": "fixed", "values": f"max_depth=3, subsample=1.0, random_state={SEED}"}]
                 ).to_csv(TABLES_DIR / "q4_grids.csv", index=False)

    best_rows, best_json, edges, curves, checks = [], {}, [], [], []
    for name in models:
        if name == "tree":
            est, best, tab, s = grid_search(name, DecisionTreeClassifier(random_state=SEED), TREE_GRID, X, y, folds)
        elif name == "forest":
            est, best, tab, s = grid_search(
                name, RandomForestClassifier(n_estimators=FOREST_N_ESTIMATORS, random_state=SEED, n_jobs=1),
                FOREST_GRID, X, y, folds)
        else:
            g = ADA_GRID if name == "adaboost" else GB_GRID
            est, best, tab, cur, s = staged_search(name, g, X, y, folds)
            curves.append(cur)
            checks.append(equivalence_check(name, g, X, y, folds))
        tab.to_csv(TABLES_DIR / f"q4_cv_results_{name}.csv", index=False)
        joblib.dump(est, model_path(name))
        best_json[name] = best
        best_rows.append({"model": name, "label": MODEL_LABELS[name], "best_params": json.dumps(best), **s})
        print(f"{name:9s} {best}  CV macro-F1 {s['cv_f1_macro_mean']:.4f}  ({s['tuning_wall_time_s']:.0f}s)")

    if partial and (MODELS_DIR / "q4_best_params.json").exists():
        old = json.loads((MODELS_DIR / "q4_best_params.json").read_text(encoding="utf-8"))["best_params"]
        best_json = {m: best_json.get(m, old.get(m)) for m in TREE_MODELS if m in best_json or m in old}
    tabs = {"q4_best_params.csv": pd.DataFrame(best_rows),
            "q4_boosting_cv_curves.csv": pd.concat(curves) if curves else pd.DataFrame(),
            "q4_staged_equivalence_check.csv": pd.DataFrame(checks)}
    for fname, t in tabs.items():
        if partial:
            t = _merge(TABLES_DIR / fname, t)
        if len(t):
            order = {m: i for i, m in enumerate(TREE_MODELS)}
            t = t.sort_values("model", key=lambda s: s.map(order), kind="stable")
            t.to_csv(TABLES_DIR / fname, index=False)
    all_curves = pd.read_csv(TABLES_DIR / "q4_boosting_cv_curves.csv")
    edges = [r for m, b in best_json.items() for r in edge_rows(m, grids[m], b, all_curves)]  # all models
    pd.DataFrame(edges).to_csv(TABLES_DIR / "q4_grid_edges.csv", index=False)
    (MODELS_DIR / "q4_best_params.json").write_text(json.dumps(
        {"seed": SEED, "selection_metric": "mean CV macro-F1, threshold 0.5", "best_params": best_json},
        indent=2), encoding="utf-8")
    print(pd.read_csv(TABLES_DIR / "q4_grid_edges.csv").to_string(index=False))
    print(pd.read_csv(TABLES_DIR / "q4_staged_equivalence_check.csv").to_string(index=False))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=TREE_MODELS,
                    help="re-tune only these models and merge into the existing tables")
    main(ap.parse_args().models)
