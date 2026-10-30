"""策略可消费的阳概率模型接口。

接口只有两个方法，且都只接受 `VisibleState`：模型不可能看到隐藏答卷或标签。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .state import VisibleState, empty_state


class ProbabilityModel(Protocol):
    def probability(self, state: VisibleState) -> float: ...

    def probabilities_batch(self, states: list[VisibleState]) -> np.ndarray: ...


class EmpiricalModel:
    """训练分区中与当前可见状态一致的样本标签频率。

    完全一致性匹配：取所有"已答项取值都相同"的训练行，返回其阳性比例。
    没有匹配行时回落到训练分区先验。真实 SCL-90 状态下匹配行罕见，
    因此该模型只用于合成机制验证与小规模确定性检查。
    """

    def __init__(self, X, y, prior: float) -> None:
        self._X = np.asarray(X, dtype=np.int64)
        self._y = np.asarray(y, dtype=np.int64)
        self._prior = float(prior)
        self._cache: dict = {}

    @property
    def prior(self) -> float:
        return self._prior

    @classmethod
    def from_arrays(cls, X, y) -> "EmpiricalModel":
        arr_X = np.asarray(X, dtype=np.int64)
        arr_y = np.asarray(y, dtype=np.int64)
        if arr_X.ndim != 2:
            raise ValueError("X must be a 2-D matrix")
        if arr_X.shape[0] != arr_y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if arr_X.shape[0] == 0:
            raise ValueError("training set is empty")
        prior = float(arr_y.mean())
        return cls(arr_X, arr_y, prior)

    def empty(self) -> VisibleState:
        return empty_state(self._X.shape[1])

    def _key(self, state: VisibleState) -> tuple:
        return (state.mask, state.values)

    def probability(self, state: VisibleState) -> float:
        key = self._key(state)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        mask = np.asarray(state.mask, dtype=bool)
        if not mask.any():
            self._cache[key] = self._prior
            return self._prior
        values = np.asarray(state.values, dtype=np.int64)
        selected = np.all(self._X[:, mask] == values[mask], axis=1)
        if not selected.any():
            value = self._prior
        else:
            value = float(self._y[selected].mean())
        self._cache[key] = value
        return value

    def probabilities_batch(self, states: list[VisibleState]) -> np.ndarray:
        return np.array([self.probability(s) for s in states], dtype=float)


__all__ = ["EmpiricalModel", "ProbabilityModel"]
