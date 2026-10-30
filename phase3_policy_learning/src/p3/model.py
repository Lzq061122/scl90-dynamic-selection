"""共同部分响应预测器。

所有策略共用同一个已拟合实例：一个 HistGradientBoosting 二分类器，
输入是 90 维向量（未答为 NaN），输出 p(y=1 | 可见状态)。
`early_stopping=False` 是刻意的：内部早停会把同人 mask 副本拆到不同侧，
破坏分组隔离。
"""

from __future__ import annotations

import hashlib
import json
import pickle
from typing import Any

import numpy as np

from .constants import N_ITEMS, TRAIN_SEED

DEFAULT_PARAMS: dict[str, Any] = {
    "max_iter": 300,
    "learning_rate": 0.06,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "max_bins": 64,
    "early_stopping": False,
}


class HistGradientModel:
    def __init__(self, estimator, params: dict[str, Any], seed: int) -> None:
        self._est = estimator
        self._params = dict(params)
        self._seed = int(seed)
        self._cache: dict = {}

    @classmethod
    def fit(cls, X, y, *, seed: int = TRAIN_SEED, **overrides) -> "HistGradientModel":
        from sklearn.ensemble import HistGradientBoostingClassifier

        arr_X = np.asarray(X, dtype=float)
        arr_y = np.asarray(y, dtype=np.int64)
        if arr_X.ndim != 2 or arr_X.shape[1] != N_ITEMS:
            raise ValueError(f"X must have {N_ITEMS} columns")
        if arr_X.shape[0] != arr_y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if arr_X.shape[0] == 0:
            raise ValueError("training set is empty")
        if len(np.unique(arr_y)) < 2:
            raise ValueError("training labels need both classes")

        params = {**DEFAULT_PARAMS, **overrides}
        estimator = HistGradientBoostingClassifier(**params, random_state=int(seed))
        estimator.fit(arr_X, arr_y)
        return cls(estimator, params, seed)

    @property
    def seed(self) -> int:
        return self._seed

    def params(self) -> dict[str, Any]:
        return dict(self._params)

    def params_hash(self) -> str:
        payload = {
            "seed": self._seed,
            "params": self._params,
            "model": pickle.dumps(self._est, protocol=4),
        }
        digest = hashlib.sha256()
        digest.update(json.dumps(payload["seed"], sort_keys=True).encode("utf-8"))
        digest.update(json.dumps(payload["params"], sort_keys=True).encode("utf-8"))
        digest.update(payload["model"])
        return digest.hexdigest()

    def _state_key(self, state) -> tuple:
        return (state.mask, state.values)

    def probability(self, state) -> float:
        key = self._state_key(state)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        value = float(self.probabilities_batch([state])[0])
        self._cache[key] = value
        return value

    def probabilities_batch(self, states: list) -> np.ndarray:
        if not states:
            return np.zeros(0, dtype=float)
        rows = np.vstack([state.as_row() for state in states])
        return self._est.predict_proba(rows)[:, 1].astype(float)

    def predict_matrix(self, rows) -> np.ndarray:
        """直接对行矩阵预测，供批量前缀评估使用。"""
        arr = np.asarray(rows, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != N_ITEMS:
            raise ValueError(f"rows must be a 2-D matrix with {N_ITEMS} columns")
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=float)
        return self._est.predict_proba(arr)[:, 1].astype(float)


__all__ = ["DEFAULT_PARAMS", "HistGradientModel"]
