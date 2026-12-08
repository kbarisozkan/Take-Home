"""Shared Q5 definitions: candidate models (frozen Q2/Q4 files), labels, colours, stored predictions.

Nothing here re-tunes or refits a model: candidates are loaded from the joblib files written by
Q2 (dummy, logreg, naive_bayes, knn) and Q4 (tree, forest, adaboost, gboost).
"""
import copy

import joblib
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, SEED

MODELS_DIR = RESULTS_DIR / "models"
PRED_DIR = RESULTS_DIR / "predictions"
N_JOBS = 2          # at most 2 worker processes / threads (6.9 GB RAM)
THRESHOLD = 0.5
B_BOOT = 10_000

CANDIDATES = ["dummy", "logreg", "naive_bayes", "knn", "tree", "forest", "adaboost", "gboost"]
SELECTABLE = [m for m in CANDIDATES if m != "dummy"]          # Dummy = reference only
SOURCE = {"dummy": "q2", "logreg": "q2", "naive_bayes": "q2", "knn": "q2",
          "tree": "q4", "forest": "q4", "adaboost": "q4", "gboost": "q4"}
MODEL_LABELS = {"dummy": "Dummy (most frequent)", "logreg": "Logistic Regression", "naive_bayes": "Naive Bayes",
                "knn": "k-NN", "tree": "Decision Tree", "forest": "Random Forest", "adaboost": "AdaBoost",
                "gboost": "Gradient Boosting"}
# same hues as Q4 for the shared models; categorical slots of the project palette, red kept for INVALID
MODEL_COLORS = {"logreg": "#257de0", "tree": "#f2a600", "forest": "#6a4ce2", "adaboost": "#00b894",
                "gboost": "#f47230", "naive_bayes": "#ee7fac", "knn": "#008a17", "dummy": "#9c9c9c"}
MODEL_MARKERS = {"logreg": "o", "tree": "s", "forest": "^", "adaboost": "D", "gboost": "v",
                 "naive_bayes": "P", "knn": "X", "dummy": "."}

FREEZE_JSON = MODELS_DIR / "q5_final_selection.json"
TEST_LOG = MODELS_DIR / "q5_test_evaluation_log.json"


def model_file(name):
    return MODELS_DIR / f"{SOURCE[name]}_{name}.joblib"


def limit_jobs(est, n_jobs=N_JOBS):
    """Copy of a fitted pipeline whose model uses at most n_jobs (predictions are unchanged)."""
    est = copy.deepcopy(est)
    params = est.named_steps["model"].get_params()
    if "n_jobs" in params:
        cur = params["n_jobs"]
        est.set_params(model__n_jobs=n_jobs if cur is None or cur < 0 or cur > n_jobs else cur)
    return est


def load_candidate(name, n_jobs=N_JOBS):
    return limit_jobs(joblib.load(model_file(name)), n_jobs)


def load_predictions(kind):
    """Probabilities of all candidates on the training partition (OOF, kind='oof') or on validation
    (kind='val'), merged from the Q2 and Q4 prediction files (rows aligned and checked)."""
    if kind == "oof":
        q2, q4 = PRED_DIR / "q2_oof_train.csv", PRED_DIR / "q4_oof_train.csv"
        keys = ["train_row", "raw_index", "fold", "y_true"]
    else:
        q2, q4 = PRED_DIR / "q2_val_predictions.csv", PRED_DIR / "q4_val_predictions.csv"
        keys = ["val_row", "raw_index", "y_true"]
    a, b = pd.read_csv(q2), pd.read_csv(q4)
    if not (a[keys].to_numpy() == b[keys].to_numpy()).all():
        raise RuntimeError(f"Q2 and Q4 {kind} prediction files are not row-aligned")
    out = b[keys].copy()
    for m in CANDIDATES:
        src = a if SOURCE[m] == "q2" else b
        out[f"{m}_proba"] = src[f"{m}_proba"].to_numpy()
        out[f"{m}_pred"] = (out[f"{m}_proba"] >= THRESHOLD).astype(int)
        if not (out[f"{m}_pred"].to_numpy() == src[f"{m}_pred"].to_numpy()).all():
            raise RuntimeError(f"stored {m} predictions differ from proba >= {THRESHOLD}")
    return out


def macro_f1_from_counts(tp, fp, fn, tn):
    """Vectorised binary macro-F1 from confusion counts (arrays allowed)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f_neg = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.0)
    return (f_pos + f_neg) / 2


def bootstrap_indices(n, b=B_BOOT, seed=SEED, chunk=200):
    """Yield chunks of instance-level bootstrap index arrays (rows sampled with replacement)."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < b:
        c = min(chunk, b - done)
        yield rng.integers(0, n, size=(c, n))
        done += c
