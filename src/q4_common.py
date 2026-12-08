"""Shared Q4 definitions (Adult, tree-based models)."""
import json

import joblib
import numpy as np

from src.config import RESULTS_DIR

MODELS_DIR = RESULTS_DIR / "models"
PRED_DIR = RESULTS_DIR / "predictions"

TREE_MODELS = ["tree", "forest", "adaboost", "gboost"]
ALL_MODELS = ["logreg"] + TREE_MODELS          # logreg = frozen Q2 model (reference)
MODEL_LABELS = {"logreg": "Logistic Regression (Q2)", "tree": "Decision Tree",
                "forest": "Random Forest", "adaboost": "AdaBoost", "gboost": "Gradient Boosting"}
MODEL_COLORS = {"logreg": "#257de0", "tree": "#f2a600", "forest": "#6a4ce2", "adaboost": "#00b894",
                "gboost": "#f47230"}
N_JOBS = 4
THRESHOLD = 0.5


def model_path(name):
    if name == "logreg":
        return MODELS_DIR / "q2_logreg.joblib"
    return MODELS_DIR / f"q4_{name}.joblib"


def load_model(name):
    return joblib.load(model_path(name))


def load_best_params():
    return json.loads((MODELS_DIR / "q4_best_params.json").read_text(encoding="utf-8"))


def original_column_map(prep):
    """Map every output column of the fitted (unscaled) ColumnTransformer to its raw input column."""
    out = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            out.extend(cols)
        elif name == "cat":
            ohe = trans.named_steps["onehot"]
            for col, cats in zip(cols, ohe.categories_):
                out.extend([col] * len(cats))
    names = prep.get_feature_names_out()
    assert len(out) == len(names)
    return np.array(out), names


def readable_names(prep):
    """'marital-status_Married-civ-spouse' -> 'marital-status = Married-civ-spouse'."""
    raw, names = original_column_map(prep)
    return [n if n == r else f"{r} = {n[len(r) + 1:]}" for r, n in zip(raw, names)]
