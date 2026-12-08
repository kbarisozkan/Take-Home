"""Leakage-safe preprocessing shared by all questions (Q1c).

Every transformer lives inside a scikit-learn Pipeline, so imputation statistics,
scaling parameters and one-hot vocabularies are learned only from the rows passed
to .fit() (the training partition, or the training folds inside cross-validation).

Variants
    build_preprocessor(scale=True)   linear / distance-based models (LogReg, k-NN, GaussianNB)
    build_preprocessor(scale=False)  tree-based models (DT, RF, AdaBoost, GB)
    build_binned_preprocessor(n)     binary indicators for BernoulliNB (numeric binned in-fold)
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

from src.config import SEED
from src.data import feature_columns

CAT_MISSING_TOKEN = "Missing"


def numeric_pipeline(scale=True):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def categorical_pipeline():
    return Pipeline([
        # Missing categories become their own level instead of being merged into the mode.
        ("impute", SimpleImputer(strategy="constant", fill_value=CAT_MISSING_TOKEN)),
        # Categories unseen during fit are encoded as an all-zero vector.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def build_preprocessor(scale=True, numeric_cols=None, categorical_cols=None):
    num, cat = feature_columns()
    num = num if numeric_cols is None else numeric_cols
    cat = cat if categorical_cols is None else categorical_cols
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline(scale), num),
            ("cat", categorical_pipeline(), cat),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_binned_preprocessor(n_bins=5, numeric_cols=None, categorical_cols=None):
    """Binary-indicator representation (used by BernoulliNB):
    numeric -> median impute -> KBinsDiscretizer(quantile, one-hot);
    categorical -> impute 'Missing' -> OneHot(handle_unknown='ignore').
    Bin edges are learned from the rows passed to .fit() only."""
    num, cat = feature_columns()
    num = num if numeric_cols is None else numeric_cols
    cat = cat if categorical_cols is None else categorical_cols
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile",
                                 quantile_method="averaged_inverted_cdf", subsample=None,
                                 random_state=SEED)),
    ])
    return ColumnTransformer(
        transformers=[("num", numeric, num), ("cat", categorical_pipeline(), cat)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model_pipeline(model, scale=True, extra_steps=None):
    """preprocess -> [extra steps, e.g. SelectKBest] -> model, all fitted together."""
    steps = [("prep", build_preprocessor(scale=scale))]
    if extra_steps:
        steps.extend(extra_steps)
    steps.append(("model", model))
    return Pipeline(steps)


# Which preprocessing variant each model family uses in later questions.
MODEL_FAMILY_VARIANT = {
    "Dummy baseline": "scaled (preprocessing has no effect on the prediction)",
    "Logistic Regression": "scaled",
    "k-Nearest Neighbors": "scaled",
    "Naive Bayes": "GaussianNB: scaled; BernoulliNB: binned (build_binned_preprocessor); chosen in Q2",
    "Decision Tree": "unscaled",
    "Random Forest": "unscaled",
    "AdaBoost": "unscaled",
    "Gradient Boosting": "unscaled",
}
