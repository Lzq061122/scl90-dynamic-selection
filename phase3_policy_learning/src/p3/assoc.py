"""train-only 两两条件分布，用作 `q_train(k|s,j)` 的显式近似。

合并方式与 p2 的 `AssociationTables.answer_distribution` 对齐：

    q(k | s, j) ∝ mean_{i ∈ top-k 已答项} P(x_j = k | x_i = v_i)

- 无已答项时直接返回边际 P(x_j = k)；
- top-k 按 P(x_j, x_i) 与边际乘积算出的互信息降序取至多 3 项，并列取较小题号；
- 只做一阶（两两）近似，不构造联合条件分布。

历史实现把联合概率连乘（等价于对每个已答项重复累计目标先验），在已答项与目标
独立时会把 0.8 强化成 0.941，因此保留为 `q_for_product` 仅供对比，不再作为默认。

本类只接收训练分区答卷矩阵，从不接收标签。
"""

from __future__ import annotations

import numpy as np

from .constants import N_ITEMS, UNANSWERED


_EPS = 1e-6
_MI_EPS = 1e-12
TOP_K = 3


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

        pj = np.clip(self._marginal, _MI_EPS, 1.0)[:, None, :, None]
        pk = np.clip(self._marginal, _MI_EPS, 1.0)[None, :, None, :]
        independent = pj * pk
        mi = np.sum(
            self._joint * np.log(np.clip(self._joint, _MI_EPS, 1.0) / independent),
            axis=(2, 3),
        )
        mi = np.maximum(0.0, mi)
        np.fill_diagonal(mi, 0.0)
        self._mi = mi

    def marginal(self) -> np.ndarray:
        return self._marginal.copy()

    def mutual_information(self) -> np.ndarray:
        return self._mi.copy()

    def condition(self, item: int, given: int, value: int) -> np.ndarray:
        """P(x_item | x_given = value)，两题都按 0-based 索引。"""
        if not 0 <= item < self._n_items or not 0 <= given < self._n_items:
            raise ValueError("item outside range")
        if given == item:
            raise ValueError("given item must differ from the target item")
        if not 0 <= value < 5:
            raise ValueError("observed value must lie in 0-4")
        column = self._joint[given, item, value, :]
        denom = float(column.sum())
        if denom <= 0.0:
            return self._marginal[item].copy()
        return column / denom

    def conditioning_items(self, item: int, candidates, top_k: int = TOP_K) -> tuple[int, ...]:
        """按与 item 的互信息降序选出至多 top_k 个已答项；并列取较小题号。"""
        if not 0 <= item < self._n_items:
            raise ValueError("item outside range")
        usable = [int(i) for i in candidates if int(i) != item and 0 <= int(i) < self._n_items]
        if not usable:
            return ()
        scored = sorted(usable, key=lambda i: (-float(self._mi[item, i]), i))
        return tuple(scored[: max(1, int(top_k))])

    def q_for(self, state, item: int) -> np.ndarray:
        """返回 (5,) 的 q(k|s,item)，item 为 0-based。"""
        if not 0 <= item < self._n_items:
            raise ValueError("item outside range")
        answered = [
            i
            for i, m in enumerate(state.mask)
            if m and i < self._n_items and state.values[i] != UNANSWERED
        ]
        if not answered:
            return self._marginal[item].copy()

        picked = self.conditioning_items(item, answered)
        weights = np.zeros(5, dtype=np.float64)
        for given in picked:
            weights += self.condition(item, given, int(state.values[given]))
        total = float(weights.sum())
        if total <= 0.0:
            return self._marginal[item].copy()
        return weights / total

    def q_for_product(self, state, item: int) -> np.ndarray:
        """历史连乘实现：P(j=k)·Π_i P(i=v_i, j=k)。

        已答项与目标独立时会把目标边际重复累计（0.8 → 0.941），仅供对比与
        历史复算，不再作为默认 q。
        """
        if not 0 <= item < self._n_items:
            raise ValueError("item outside range")
        answered = [
            (i, int(state.values[i]))
            for i, m in enumerate(state.mask)
            if m and i < self._n_items and state.values[i] != UNANSWERED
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


__all__ = ["TrainAnswers", "TOP_K"]
