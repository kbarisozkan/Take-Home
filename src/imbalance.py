"""Training-only random oversampling as a meta-estimator.

RandomOverSampledClassifier resamples only the data passed to .fit(); prediction data are
never resampled. Inside cross_val_predict / GridSearchCV this means oversampling happens in
the training folds only, and the held-out fold keeps its original class distribution.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class RandomOverSampledClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, random_state=None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        n_max = counts.max()
        idx = [np.arange(len(y))]
        for c, n in zip(classes, counts):
            if n < n_max:
                idx.append(rng.choice(np.flatnonzero(y == c), size=n_max - n, replace=True))
        idx = np.concatenate(idx)
        X_res = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(X_res, y[idx])
        self.classes_ = self.estimator_.classes_
        self.n_added_ = int(len(idx) - len(y))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
