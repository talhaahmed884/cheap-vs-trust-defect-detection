"""Rung 1: SVM on the hand-crafted features of ``ladder.features``.

The HOG block has ~20x more dimensions than LBP or colour. Plain standardisation
would let HOG dominate every distance, so :class:`BlockScaler` standardises each
feature and then divides each block by sqrt(block size): every family then
contributes about equally to the SVM kernel.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

PARAM_GRID = [
    {"svm__kernel": ["linear"], "svm__C": [0.01, 0.1, 1, 10]},
    {"svm__kernel": ["rbf"], "svm__C": [0.1, 1, 10, 100], "svm__gamma": [0.03, 0.1, 0.3, 1.0]},
]


class BlockScaler(BaseEstimator, TransformerMixin):
    def __init__(self, blocks: dict[str, slice] | None = None):
        self.blocks = blocks

    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-8
        weights = np.ones(X.shape[1], dtype=np.float64)
        for sl in (self.blocks or {"all": slice(0, X.shape[1])}).values():
            weights[sl] = 1.0 / np.sqrt(sl.stop - sl.start)
        self.weights_ = weights
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_ * self.weights_


def build_svm_search(blocks: dict[str, slice], seed: int = 0, inner_folds: int = 3) -> GridSearchCV:
    pipe = Pipeline([("scale", BlockScaler(blocks)), ("svm", SVC(class_weight="balanced"))])
    cv = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, PARAM_GRID, scoring="f1", cv=cv, n_jobs=-1, refit=True)


def svm_param_count(model: Pipeline) -> int:
    """Stored numbers the fitted model needs at inference: support vectors, dual
    coefficients, intercept, plus the scaler's mean/scale/weights."""
    svm: SVC = model.named_steps["svm"]
    n_sv, n_feat = svm.support_vectors_.shape
    return n_sv * n_feat + n_sv + 1 + 3 * n_feat
