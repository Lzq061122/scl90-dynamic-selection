"""固定题序与确定性早停基线。"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .replay import bound_early_stop


def item_auc_value(x: np.ndarray, y: np.ndarray) -> float:
    auc = roc_auc_score(y, x)
    return max(auc, 1.0 - auc)


def rank_items_by_auc(X: np.ndarray, y: np.ndarray) -> list[int]:
    scores = [item_auc_value(X[:, j], y) for j in range(X.shape[1])]
    order = sorted(range(X.shape[1]), key=lambda j: (-scores[j], j))
    return [j + 1 for j in order]


def fit_fixed_lr(
    X: np.ndarray, y: np.ndarray, order: list[int], k: int, seed: int
) -> Pipeline:
    cols = [item - 1 for item in order[:k]]
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(max_iter=3000, solver="lbfgs", random_state=seed),
            ),
        ]
    )
    model.fit(X[:, cols], y)
    return model


def fixed_lr_proba(model: Pipeline, X: np.ndarray, order: list[int], k: int) -> np.ndarray:
    cols = [item - 1 for item in order[:k]]
    return model.predict_proba(X[:, cols])[:, 1]


def bound_arrays(X: np.ndarray, order: list[int]) -> tuple[np.ndarray, np.ndarray]:
    costs = np.empty(len(X), dtype=int)
    labels = np.empty(len(X), dtype=int)
    for i, row in enumerate(X):
        out = bound_early_stop(row, order)
        costs[i] = out["cost"]
        labels[i] = out["label"]
    return costs, labels
