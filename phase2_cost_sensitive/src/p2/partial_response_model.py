"""部分答卷条件预测模型。

思路：把“未答”编码为 NaN，训练时对每条完整答卷随机遮蔽若干题，迫使模型学习
P(Y=1 | 已答集合、已答分数)。NaN 与真实的 0 分在特征空间里是两个不同取值，
因此模型不会把“没问”误当成“答了 0”。

该模型只用于回放中的概率估计；任何候选题的答案都来自训练集统计，而不是测试者
的未答分数。
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .config import MASK_LEVELS, N_ITEMS, N_MASK_DRAWS


def mask_matrix(X: np.ndarray, rng: np.random.Generator, levels=MASK_LEVELS) -> np.ndarray:
    """随机遮蔽：每行精确保留抽中的“已答题量”列，其余置 NaN。"""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    m = rng.choice(np.asarray(levels, dtype=int), size=n)
    order = np.argsort(rng.random((n, p)), axis=1)
    keep = np.zeros((n, p), dtype=bool)
    for i in range(n):
        keep[i, order[i, : m[i]]] = True
    out = X.copy()
    out[~keep] = np.nan
    return out


class PartialResponseModel:
    def __init__(
        self,
        seed: int = 0,
        n_draws: int = N_MASK_DRAWS,
        max_iter: int = 300,
        learning_rate: float = 0.06,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 40,
        l2_regularization: float = 1.0,
    ):
        self.seed = seed
        self.n_draws = n_draws
        self.params = dict(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_bins=64,
            random_state=seed,
        )
        self.clf: HistGradientBoostingClassifier | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PartialResponseModel":
        rng = np.random.default_rng(self.seed)
        blocks = []
        targets = []
        for _ in range(self.n_draws):
            blocks.append(mask_matrix(X, rng))
            targets.append(np.asarray(y))
        Z = np.vstack(blocks)
        yy = np.concatenate(targets)
        self.clf = HistGradientBoostingClassifier(**self.params)
        self.clf.fit(Z, yy)
        return self

    def predict_masked(self, Z: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("model is not fitted")
        return self.clf.predict_proba(np.asarray(Z, dtype=float))[:, 1]

    def predict_state(self, answers: dict[int, int]) -> float:
        """answers 的键是 0-based 题号，值为 0–4 分。未出现的题视为未答。"""
        row = np.full((1, N_ITEMS), np.nan, dtype=float)
        for j, a in answers.items():
            row[0, int(j)] = float(a)
        return float(self.predict_masked(row)[0])

    def state_vector(self, answers: dict[int, int]) -> np.ndarray:
        row = np.full(N_ITEMS, np.nan, dtype=float)
        for j, a in answers.items():
            row[int(j)] = float(a)
        return row


def state_matrix(answers: dict[int, int], items, values) -> np.ndarray:
    """为一个状态构造“候选题取不同答案”的批量矩阵，用于一次性预测。"""
    base = np.full(N_ITEMS, np.nan, dtype=float)
    for j, a in answers.items():
        base[int(j)] = float(a)
    rows = np.repeat(base[None, :], len(items) * len(values), axis=0)
    k = 0
    for j in items:
        for v in values:
            rows[k, int(j)] = float(v)
            k += 1
    return rows
