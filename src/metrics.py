"""Shared binary-classification metrics (positive class 1 = '>50K')."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_fscore_support, roc_auc_score,
)

CLASS_NAMES = {0: "<=50K", 1: ">50K"}


def summary_metrics(y, pred, proba=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
        "fnr": fn / (fn + tp) if fn + tp else np.nan,
    }
    if proba is not None:
        out["roc_auc"] = roc_auc_score(y, proba)
        out["pr_auc"] = average_precision_score(y, proba)
    return out


def per_class_table(y, pred):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    rows = []
    for c in (0, 1):
        rows.append({"class": CLASS_NAMES[c], "precision": p[c], "recall": r[c], "f1": f[c],
                     "support": int(s[c]), "n_correct": int(cm[c, c]),
                     "n_errors": int(s[c] - cm[c, c]), "error_rate": 1 - r[c]})
    return pd.DataFrame(rows)


def best_threshold(y, proba, grid=None):
    """Threshold maximising macro-F1 on (out-of-fold) probabilities; ties -> closest to 0.5."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    scores = np.array([f1_score(y, (proba >= t).astype(int), average="macro", zero_division=0)
                       for t in grid])
    best = np.flatnonzero(scores == scores.max())
    t = grid[best[np.argmin(np.abs(grid[best] - 0.5))]]
    return float(t), pd.DataFrame({"threshold": grid, "macro_f1": scores})


def proba_pos(estimator, X):
    return estimator.predict_proba(X)[:, 1]


def f1_at_threshold(estimator, X, y, threshold=0.5):
    """Macro-F1 with the explicit rule P(>50K) >= threshold (ties at 0.5 go to the positive class)."""
    return f1_score(y, (proba_pos(estimator, X) >= threshold).astype(int), average="macro", zero_division=0)


def accuracy_at_threshold(estimator, X, y, threshold=0.5):
    return accuracy_score(y, (proba_pos(estimator, X) >= threshold).astype(int))


THRESHOLD_SCORERS = {"f1_macro": f1_at_threshold, "accuracy": accuracy_at_threshold}
