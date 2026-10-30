"""train-only 两两条件分布，用作 `q_train(k|s,j)` 的显式近似。

B 文档要求"先复用旧两两 q 作明确近似"，因此这里只估计单题边缘与两题联合，
再用成对条件做乘积式更新：

    q(k | s, j) ∝ P(j=k) · Π_{i∈s} P(j=k | i=v_i)

因为分母 P(i=v_i) 与 k 无关，归一化后等价于直接用联合概率连乘。
本类只接收训练分区答卷矩阵，从不接收标签。
"""

from __future__ import annotations

import numpy as np

from .constants import N_ITEMS, UNANSWERED


_EPS = 1e-6


class TrainAnswers:
    """训练分区答卷上的边缘/联合分布表。"""

    def __init__(self, X) -> None:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError("X must be a 2-D matrix")
        if arr.shape[1] < 1 or arr.shape[1] > N_ITEMS:
            raise ValueError(f"X must have 1-{N_ITEMS} columns")
        if arr.shape[0] == 0:
            raise ValueError("X must have at least one row")
        arr = arr.astype(np.int64)
        if arr.min() < 0 or arr.max() > 4:
            raise ValueError("X values must lie in 0-4")

        self._n_items = int(arr.shape[1])
        self._n_rows = int(arr.shape[0])
        onehot = np.zeros((self._n_rows, self._n_items, 5), dtype=np.float32)
        rows = np.arange(self._n_rows)[:, None]
        cols = np.arange(self._n_items)[None, :]
        onehot[rows, cols, arr] = 1.0

        marginal = onehot.mean(axis=0)
        joint = np.einsum("ria,rjb->ijab", onehot, onehot, optimize=True)
        joint /= float(self._n_rows)

        self._marginal = marginal.astype(np.float64)
        self._joint = joint.astype(np.float64)

    def marginal(self) -> np.ndarray:
        return self._marginal.copy()

    def q_for(self, state, item: int) -> np.ndarray:
        """返回 (5,) 的 q(k|s,item)，item 为 0-based。"""
        if not 0 <= item < self._n_items:
            raise ValueError("item outside range")
        answered = [
            (i, int(state.values[i]))
            for i, m in enumerate(state.mask)
            if m and state.values[i] != UNANSWERED
        ]
        if not answered:
            return self._marginal[item].copy()

        logw = np.log(self._marginal[item] + _EPS)
        for i, value in answered:
            logw = logw + np.log(self._joint[i, item, value] + _EPS)
        logw -= float(np.max(logw))
        weights = np.exp(logw)
        return weights / weights.sum()

    def q_matrix(self, state) -> np.ndarray:
        """返回 (N_ITEMS, 5)；已答题行置 0，避免下游误用。"""
        out = np.zeros((self._n_items, 5), dtype=np.float64)
        for item in range(self._n_items):
            if state.is_answered(item + 1):
                continue
            out[item] = self.q_for(state, item)
        return out


__all__ = ["TrainAnswers"]
