"""固定题序与 EIG 动态选题。

固定题序
--------
- `natural`      : 1..90 自然顺序
- `l1_order`     : 训练集 L1 逻辑回归 |系数| 排序（Phase 2 冻结做法）
- `greedy_order` : 训练集内部再切分后的贪心前向选择（每步最大化内部验证集平衡准确率）
- `random_order` : 每个受测者一条随机排列（信息不可知对照）

动态选题
--------
- `eig_dynamic`  : 期望信息增益，条件分布用训练集两两列联表的 top-3 平均近似，
                   与 Phase 2 `p2.question_selector` 同构，便于与历史结果配对比较。

所有信息只来自训练集；候选池与已答题的互信息同样只在训练集上估计。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .config import CANDIDATE_POOL, EIG_TOP_K_ASSOC, N_ITEMS, N_VALUES


# --------------------------------------------------------------------------
# 训练集统计
# --------------------------------------------------------------------------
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
        pj = np.clip(self.marginal, eps, 1.0)[:, None, :, None]
        pk = np.clip(self.marginal, eps, 1.0)[None, :, None, :]
        self.mi = np.maximum(
            0.0,
            np.sum(self.joint * np.log(np.clip(self.joint, eps, 1.0) / (pj * pk)), axis=(2, 3)),
        )
        np.fill_diagonal(self.mi, 0.0)
        # P(x_j = a | x_k = b)：先按 [j, k, a, b] 归一化，再转置成 [j, k, b, a]，
        # 使取条件分布时可以直接用“已答题的取值”索引第 3 轴。
        denom = self.joint.sum(axis=2)  # (p, p, 5) = P(x_k = b)
        safe = np.clip(denom, eps, None)
        cond_ab = self.joint / safe[:, :, None, :]
        self.cond = np.transpose(cond_ab, (0, 1, 3, 2))  # [j, k, b, a]

    def marginal_dist(self, j: int) -> np.ndarray:
        return self.marginal[j].copy()


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


# --------------------------------------------------------------------------
# 固定题序
# --------------------------------------------------------------------------
def natural_order() -> list[int]:
    return list(range(1, N_ITEMS + 1))


def l1_order(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> tuple[list[int], float]:
    """按 L1 逻辑回归 |系数| 排序；零系数题用单题 AUC 兜底（Phase 2 做法）。"""
    best, best_c, best_auc = None, None, -1.0
    for C in (0.05, 0.1, 0.3, 1.0):
        model = LogisticRegression(
            penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=0
        ).fit(X_tr, y_tr)
        p = model.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_va, p)
        if auc > best_auc:
            best, best_c, best_auc = model, C, auc
    coef = np.abs(best.coef_[0])
    aucs = np.array([roc_auc_score(y_tr, X_tr[:, j]) for j in range(X_tr.shape[1])])
    aucs = np.where(aucs < 0.5, 1 - aucs, aucs)
    auc_rank = {int(j): i for i, j in enumerate(np.argsort(-aucs))}
    items = list(range(1, X_tr.shape[1] + 1))
    items.sort(key=lambda j: (-coef[j - 1], auc_rank.get(j - 1, 10**6)))
    return items, float(best_c)


def _fit_inner_lr(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(max_iter=200, solver="lbfgs").fit(X, y)


def greedy_order(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    k_max: int,
    seed: int,
    inner_frac: float = 0.15,
) -> tuple[list[int], list[float]]:
    """贪心前向固定题序（train-only）。

    在训练集内部再切出 `inner_frac` 作为打分集：每步枚举剩余题，
    用"已选题 + 候选"拟合逻辑回归并在内部打分集上计算平衡准确率，取最优。
    测试集与验证集都不参与题序生成。
    """
    idx = np.arange(len(X_tr))
    fit_idx, score_idx = train_test_split(
        idx, test_size=inner_frac, random_state=seed, stratify=y_tr
    )
    Xf, yf = X_tr[fit_idx], y_tr[fit_idx]
    Xs, ys = X_tr[score_idx], y_tr[score_idx]
    pos = ys.sum()
    neg = len(ys) - pos

    selected: list[int] = []
    history: list[float] = []
    for _ in range(min(k_max, X_tr.shape[1])):
        best_j, best_score = -1, -1.0
        for j in range(X_tr.shape[1]):
            if j in selected:
                continue
            cols = selected + [j]
            model = _fit_inner_lr(Xf[:, cols], yf)
            pred = model.predict(Xs[:, cols])
            tpr = pred[ys == 1].mean() if pos else 0.0
            tnr = 1 - pred[ys == 0].mean() if neg else 0.0
            score = 0.5 * (tpr + tnr)
            if score > best_score:
                best_j, best_score = j, score
        if best_j < 0:
            break
        selected.append(int(best_j))
        history.append(float(best_score))
    return [j + 1 for j in selected], history


def random_orders(n: int, k_max: int, seed: int) -> np.ndarray:
    """每行一条随机排列的前 k_max 个题（0-based）。"""
    rng = np.random.default_rng(seed + 7)
    out = np.empty((n, k_max), dtype=np.int16)
    for i in range(n):
        out[i] = rng.permutation(N_ITEMS)[:k_max]
    return out


def fixed_plan(order: list[int], n: int, k_max: int) -> np.ndarray:
    """把共享题序展开成 (n, k_max) 的计划矩阵（0-based）。"""
    plan = np.asarray([o - 1 for o in order[:k_max]], dtype=np.int16)
    if plan.size < k_max:
        raise ValueError(f"order too short: {plan.size} < {k_max}")
    return np.tile(plan, (n, 1))


# --------------------------------------------------------------------------
# EIG 动态选题
# --------------------------------------------------------------------------
class EigSelector:
    """逐步选择期望信息增益最大的题。

    与 Phase 2 的差异（已在报告中声明）：
    1. 条件分布近似保留 top-3 互信息已答题平均；
    2. 候选池按“与已答集合的互信息和”排序取前 `pool` 个；
    3. 批量锁步实现：同一步内所有受测者并行评价候选，不改变逐样本语义。
    """

    def __init__(self, tables: AssociationTables, pool: int = CANDIDATE_POOL, top_k: int = EIG_TOP_K_ASSOC):
        self.tables = tables
        self.pool = pool
        self.top_k = top_k

    def candidate_pool(self, asked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (候选索引 n×pool, 有效候选数)；无已答题时按边际互信息和排序。"""
        mi = self.tables.mi  # (90,90)
        n = asked.shape[0]
        asked_f = asked.astype(float)
        score = mi @ asked_f.T  # (90, n)
        empty = asked_f.sum(axis=1) == 0
        if empty.any():
            score[:, empty] = mi.sum(axis=1)[:, None]
        score = np.where(asked.T, -np.inf, score)  # 已答题不可再选
        order = np.argsort(-score, axis=0, kind="stable")[: self.pool]  # (pool, n)
        return order.T.astype(np.int16), asked.shape[1] - asked.sum(axis=1)

    def _weights(self, cand: np.ndarray, asked: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """P(x_j = v | 已答) 的 top-k 近似，(n, 5)。j 逐行不同。

        只对真正已答的题取条件分布；已答题不足 top_k 时按实际数量平均。
        """
        n = asked.shape[0]
        mi_j = self.tables.mi[cand]                       # (n, 90)
        score = np.where(asked, mi_j, -np.inf)            # (n, 90)
        k = max(1, min(self.top_k, asked.shape[1]))
        top = np.argsort(-score, axis=1, kind="stable")[:, :k]
        rows = np.arange(n)[:, None]
        valid = np.take_along_axis(asked, top, axis=1)    # (n, k) 该槽位是否真的已答
        vals = np.nan_to_num(np.take_along_axis(Z, top, axis=1), nan=0).astype(int)
        cond = self.tables.cond[cand[:, None], top, vals]  # (n, k, 5)
        denom = valid.sum(axis=1, keepdims=True).astype(float)
        denom = np.maximum(denom, 1.0)
        w = (cond * valid[:, :, None]).sum(axis=1) / denom
        w = np.clip(w, 1e-9, None)
        return w / w.sum(axis=1, keepdims=True)

    def select(
        self,
        model,
        Z: np.ndarray,
        asked: np.ndarray,
        p_now: np.ndarray,
    ) -> np.ndarray:
        """返回每行的下一个题（0-based）。"""
        n = Z.shape[0]
        pool_idx, _ = self.candidate_pool(asked)  # (n, pool)
        h_now = entropy(p_now)
        best_item = np.full(n, -1, dtype=np.int16)
        best_gain = np.full(n, -np.inf)
        any_answered = bool(asked.any())

        rows = np.arange(n)
        for c in range(pool_idx.shape[1]):
            cand = pool_idx[:, c]
            valid = cand >= 0
            if not valid.any():
                continue
            cand_safe = np.where(valid, cand, 0)

            # 对每个候选 j：一次性预测 5 种取值下的 p_after
            hypo = np.repeat(Z, N_VALUES, axis=0)
            r = np.arange(n * N_VALUES)          # 假设状态的行号 0..5n-1
            cc = np.repeat(cand_safe, N_VALUES)
            vv = np.tile(np.arange(N_VALUES, dtype=float), n)
            hypo[r, cc] = vv
            p_after = model.predict_masked(hypo).reshape(n, N_VALUES)
            h_after = entropy(p_after)  # (n,5)
            if any_answered:
                w = self._weights(cand_safe, asked, Z)
            else:
                w = self.tables.marginal[cand_safe]
            exp_h = (w * h_after).sum(axis=1)
            gain = np.where(valid, h_now - exp_h, -np.inf)
            better = gain > best_gain + 1e-12
            best_gain = np.where(better, gain, best_gain)
            best_item = np.where(better, cand_safe, best_item)

        return best_item
