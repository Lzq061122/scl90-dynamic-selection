"""共同部分响应预测器。

所有策略共用同一个已拟合实例：一个 HistGradientBoosting 二分类器，
输入是 90 维向量（未答为 NaN），输出 p(y=1 | 可见状态)。

两点是刻意的：
- `early_stopping=False`：内部早停会把同人 mask 副本拆到不同侧，破坏分组隔离。
- 训练集包含随机遮蔽副本：完整答卷直接拟合会让未见过的部分答卷落到
  HGB 的缺失值默认分支，零题与少题状态的概率与先验严重不一致。遮蔽只依赖
  X 与预注册 seed，不读标签。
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

DEFAULT_MASK_CONFIG: dict[str, Any] = {
    "k_grid": (0, 1, 5, 10, 20, 40),
    "repeats": 1,
    "seed": 20261102,
}


def masked_rows(X, y=None, *, k_grid=DEFAULT_MASK_CONFIG["k_grid"], repeats: int = 1, seed: int = DEFAULT_MASK_CONFIG["seed"]):
    """返回 (rows, labels)：原始行 + 每个 (k, repeat) 的随机遮蔽副本。

    遮蔽只依赖 X 与 seed；labels 为 None 时只返回行。
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("X must be a 2-D matrix")
    n_rows, n_cols = arr.shape
    if repeats < 1:
        raise ValueError("repeats must be positive")

    rng = np.random.default_rng(int(seed))
    blocks = [arr]
    for k in k_grid:
        keep_k = int(k)
        if keep_k < 0:
            raise ValueError("k_grid entries must be non-negative")
        if keep_k >= n_cols:
            continue  # 保留全部题目等价于原始行，已包含
        for _ in range(int(repeats)):
            block = np.full((n_rows, n_cols), np.nan)
            if keep_k > 0:
                order = np.argsort(rng.random((n_rows, n_cols)), axis=1)
                keep = order[:, :keep_k]
                np.put_along_axis(block, keep, np.take_along_axis(arr, keep, axis=1), axis=1)
            blocks.append(block)

    rows = np.vstack(blocks)
    if y is None:
        return rows, None
    labels = np.asarray(y, dtype=np.int64)
    full = np.concatenate([labels] * len(blocks))
    return rows, full


class HistGradientModel:
    def __init__(
        self,
        estimator,
        params: dict[str, Any],
        seed: int,
        mask_config: dict[str, Any] | None = None,
        prior: float | None = None,
    ) -> None:
        self._est = estimator
        self._params = dict(params)
        self._seed = int(seed)
        self._mask = dict(mask_config or DEFAULT_MASK_CONFIG)
        self._prior = float(prior) if prior is not None else 0.5
        self._cache: dict = {}

    @classmethod
    def fit(
        cls,
        X,
        y,
        *,
        seed: int = TRAIN_SEED,
        mask_config: dict[str, Any] | None = None,
        **overrides,
    ) -> "HistGradientModel":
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

        mask_cfg = dict(DEFAULT_MASK_CONFIG if mask_config is None else mask_config)
        rows, labels = masked_rows(
            arr_X,
            arr_y,
            k_grid=mask_cfg["k_grid"],
            repeats=int(mask_cfg["repeats"]),
            seed=int(mask_cfg["seed"]),
        )

        params = {**DEFAULT_PARAMS, **overrides}
        estimator = HistGradientBoostingClassifier(**params, random_state=int(seed))
        estimator.fit(rows, labels)
        return cls(estimator, params, seed, mask_cfg, float(np.mean(arr_y)))

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def prior(self) -> float:
        return self._prior

    def params(self) -> dict[str, Any]:
        return {**self._params, "mask": self._mask}

    def params_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(json.dumps(self._seed, sort_keys=True).encode("utf-8"))
        digest.update(json.dumps(self.params(), sort_keys=True).encode("utf-8"))
        digest.update(pickle.dumps(self._est, protocol=4))
        return digest.hexdigest()

    def _state_key(self, state) -> tuple:
        return (state.mask, state.values)

    def probability(self, state) -> float:
        if state.n_answered == 0:
            return self._prior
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
        out = np.full(len(states), self._prior, dtype=float)
        filled = [i for i, state in enumerate(states) if state.n_answered > 0]
        if filled:
            rows = np.vstack([states[i].as_row() for i in filled])
            out[filled] = self._est.predict_proba(rows)[:, 1].astype(float)
        return out

    def predict_matrix(self, rows) -> np.ndarray:
        """直接对行矩阵预测，供批量前缀评估使用。

        整行为 NaN（尚未回答任何题）时返回训练先验，与 `probability(empty_state())` 一致。
        """
        arr = np.asarray(rows, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != N_ITEMS:
            raise ValueError(f"rows must be a 2-D matrix with {N_ITEMS} columns")
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=float)
        out = np.full(arr.shape[0], self._prior, dtype=float)
        observed = ~np.all(np.isnan(arr), axis=1)
        if observed.any():
            out[observed] = self._est.predict_proba(arr[observed])[:, 1].astype(float)
        return out


__all__ = ["DEFAULT_MASK_CONFIG", "DEFAULT_PARAMS", "HistGradientModel", "masked_rows"]
