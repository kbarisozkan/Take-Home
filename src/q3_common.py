"""Shared Q3 definitions: model names, paths, metrics, frozen configuration access."""
import json

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import RESULTS_DIR

MODELS_DIR = RESULTS_DIR / "models"
PRED_DIR = RESULTS_DIR / "predictions"
FINAL_CONFIG = MODELS_DIR / "q3_final_config.json"

MODEL_ORDER = ["dummy", "ols", "ridge", "lasso", "tree", "forest"]
MODEL_LABELS = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
                "tree": "Decision Tree", "forest": "Random Forest"}
MODEL_COLORS = {"dummy": "#666666", "ols": "#257de0", "ridge": "#f47230", "lasso": "#00b894",
                "tree": "#f2a600", "forest": "#6a4ce2"}
N_JOBS = 4


def regression_metrics(y, pred):
    return {"mae": mean_absolute_error(y, pred),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": r2_score(y, pred)}


def model_path(name):
    return MODELS_DIR / f"q3_{name}.joblib"


def load_model(name):
    return joblib.load(model_path(name))


def load_final_config():
    return json.loads(FINAL_CONFIG.read_text(encoding="utf-8"))
