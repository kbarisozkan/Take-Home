"""Fixed cross-validation folds inside the training partition (shared by Q1d, Q2, Q4, Q5).

StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED) on the training labels.
The fold id of every training row is stored in data/cv_folds_train.json; later calls verify
that the regenerated folds are identical to the stored ones.
"""
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.config import CV_FOLDS, DATA_DIR, SEED

CV_FOLDS_JSON = DATA_DIR / "cv_folds_train.json"


def get_train_folds(y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y_train)), y_train))
    fold_id = np.empty(len(y_train), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    if CV_FOLDS_JSON.exists():
        stored = json.loads(CV_FOLDS_JSON.read_text(encoding="utf-8"))
        if stored["fold_id"] != fold_id.tolist():
            raise RuntimeError("Regenerated CV folds differ from data/cv_folds_train.json")
    else:
        CV_FOLDS_JSON.write_text(json.dumps({
            "method": f"StratifiedKFold(n_splits={CV_FOLDS}, shuffle=True, random_state={SEED})",
            "applies_to": "training partition rows, in the order of data/splits.json['indices']['train']",
            "fold_id": fold_id.tolist(),
        }), encoding="utf-8")
    return folds
