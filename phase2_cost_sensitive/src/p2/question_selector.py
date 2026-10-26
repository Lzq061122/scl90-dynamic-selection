"""候选题价值：一阶条件分布 + 期望信息增益。

对状态 s 与候选题 j：
    V(j | s) = H(p_s) - Σ_a P(a | s) · H(p_{s ∪ {j:a}})
其中 p 由部分答卷模型给出，P(a | s) 用训练集的列联表近似：
取已答题中与 j 互信息最大的若干题，对其条件分布取平均。这是一阶近似，
不是完整的联合条件分布，误差在报告中说明。
"""

from __future__ import annotations

import numpy as np

from .config import CANDIDATE_POOL, N_ITEMS, N_VALUES
from .partial_response_model import state_matrix


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


class AssociationTables:
    """训练集上的边际分布、两两互信息与条件分布（5×5）。"""

    def __init__(self, X: np.ndarray):
        X = np.asarray(X, dtype=int)
        n, p = X.shape
        self.marginal = np.zeros((p, N_VALUES))
        for j in range(p):
            self.marginal[j] = np.bincount(X[:, j], minlength=N_VALUES) / n

        self.joint = np.zeros((p, p, N_VALUES, N_VALUES))
        for j in range(p):
            for k in range(p):
                idx = X[:, j] * N_VALUES + X[:, k]
                counts = np.bincount(idx, minlength=N_VALUES * N_VALUES)
                self.joint[j, k] = (counts / n).reshape(N_VALUES, N_VALUES)

        eps = 1e-12
        pj = np.clip(self.marginal, eps, 1)[:, None, :, None]
        pk = np.clip(self.marginal, eps, 1)[None, :, None, :]
        outer = pj * pk
        self.mi = np.maximum(
            0.0, np.sum(self.joint * np.log(np.clip(self.joint, eps, 1) / outer), axis=(2, 3))
        )
        np.fill_diagonal(self.mi, 0.0)

    def condition(self, j: int, k: int, value: int) -> np.ndarray:
        denom = self.joint[j, k].sum(axis=0)[value]
        if denom <= 0:
            return self.marginal[j].copy()
        return self.joint[j, k][:, value] / denom

    def answer_distribution(self, j: int, answers: dict[int, int], top_k: int = 3) -> np.ndarray:
        """P(x_j | 已答)，用与 j 互信息最高的已答题的条件分布平均。"""
        if not answers:
            return self.marginal[j].copy()
        items = np.array(list(answers.keys()))
        mi = self.mi[j, items]
        order = np.argsort(-mi)[:top_k]
        dist = np.zeros(N_VALUES)
        for idx in order:
            k = int(items[idx])
            dist += self.condition(j, k, int(answers[k]))
        dist /= max(1, len(order))
        total = dist.sum()
        return dist / total if total > 0 else self.marginal[j].copy()


class ExpectedInfoGainSelector:
    def __init__(self, tables: AssociationTables, pool: int = CANDIDATE_POOL):
        self.tables = tables
        self.pool = pool

    def candidate_pool(self, answered: dict[int, int]) -> list[int]:
        remaining = [j for j in range(N_ITEMS) if j not in answered]
        if not remaining:
            return []
        if not answered:
            score = self.tables.mi.sum(axis=1)
        else:
            items = list(answered.keys())
            score = self.tables.mi[:, items].sum(axis=1)
        remaining.sort(key=lambda j: -score[j])
        return remaining[: self.pool]

    def score(self, model, answers: dict[int, int], p_now: float) -> tuple[int | None, list[tuple[int, float]]]:
        items = self.candidate_pool(answers)
        if not items:
            return None, []
        values = list(range(N_VALUES))
        Z = state_matrix(answers, items, values)
        p_after = model.predict_masked(Z).reshape(len(items), len(values))
        h_now = float(_entropy(np.array([p_now]))[0])
        scored = []
        for idx, j in enumerate(items):
            w = self.tables.answer_distribution(j, answers)
            e_h = float(np.dot(w, _entropy(p_after[idx])))
            scored.append((int(j), h_now - e_h))
        scored.sort(key=lambda x: -x[1])
        best = scored[0][0]
        return best, scored

    def select_with_prob(self, model, answers: dict[int, int]) -> tuple[int | None, float]:
        """一次批量预测同时得到当前概率与最优候选题。"""
        items = self.candidate_pool(answers)
        base = np.full(N_ITEMS, np.nan, dtype=float)
        for j, a in answers.items():
            base[int(j)] = float(a)
        if not items:
            return None, float(model.predict_masked(base[None, :])[0])
        values = list(range(N_VALUES))
        Z = state_matrix(answers, items, values)
        p_all = model.predict_masked(np.vstack([base[None, :], Z]))
        p_now = float(p_all[0])
        p_after = p_all[1:].reshape(len(items), len(values))
        h_now = float(_entropy(np.array([p_now]))[0])
        scored = []
        for idx, j in enumerate(items):
            w = self.tables.answer_distribution(j, answers)
            e_h = float(np.dot(w, _entropy(p_after[idx])))
            scored.append((int(j), h_now - e_h))
        scored.sort(key=lambda x: -x[1])
        return scored[0][0], p_now
