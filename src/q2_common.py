"""Shared Q2 definitions: model names, paths, loading of tuned models."""
import json

import joblib

from src.config import RESULTS_DIR

MODELS_DIR = RESULTS_DIR / "models"
PRED_DIR = RESULTS_DIR / "predictions"

MODEL_ORDER = ["dummy", "logreg", "naive_bayes", "knn"]
MODEL_LABELS = {"dummy": "Dummy (most_frequent)", "logreg": "Logistic Regression",
                "naive_bayes": "Naive Bayes", "knn": "k-NN (scaled)"}
N_JOBS = 4


def model_path(name):
    return MODELS_DIR / f"q2_{name}.joblib"


def load_model(name):
    return joblib.load(model_path(name))


def load_best_params():
    return json.loads((MODELS_DIR / "q2_best_params.json").read_text(encoding="utf-8"))


def load_selection():
    return json.loads((MODELS_DIR / "q2_selection.json").read_text(encoding="utf-8"))
