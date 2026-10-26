"""Phase 2 基线：贪心前向固定短表、Phase 1 风格决策树、确定性上下界早停。"""

from __future__ import annotations

from . import config  # noqa: F401  确保 Phase 1 的 src 在 sys.path 上

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba
from scl90ml.baselines import rank_items_by_auc
from scl90ml.baselines import rank_items_by_auc as single_item_order  # noqa: F401
from scl90ml.metrics import binary_metrics
from scl90ml.replay import AnswerGuard, bound_early_stop, replay_tree
from scl90ml.tree_models import tune_threshold

from .config import PHASE1_TREE

DEFAULT_THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def fixed_lr_curve(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    order: list[int],
    ks,
    thrs=DEFAULT_THRS,
    seed: int = 0,
) -> list[dict]:
    """固定题序取前 K 题 + 逻辑回归，在验证集上扫描阈值；每个 K 单独训练。"""
    rows = []
    for k in ks:
        k = int(k)
        if k < 1 or k > len(order):
            continue
        model = fit_fixed_lr(X_tr, y_tr, order, k, seed)
        p_va = fixed_lr_proba(model, X_va, order, k)
        for thr in thrs:
            m = binary_metrics(y_va, (p_va >= thr).astype(int))
            rows.append(
                {
                    "k": k,
                    "thr": float(thr),
                    "cost_mean": float(k),
                    "recall": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                }
            )
    return rows


def _fit_lr(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """与 `scl90ml.baselines.fit_fixed_lr` 同构（标准化 + lbfgs），保证选序与最终模型一致。"""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ]
    ).fit(X, y)


def greedy_forward_order(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    k_max: int = 30,
    seed: int = 0,
) -> tuple[list[int], list[float]]:
    """按验证集平衡准确率做贪心前向选择，返回 1-based 题序与每步得分。

    这是对 Phase 1 "单题 AUC 排序"的加强基线：它显式考虑题目的联合预测价值。
    """
    selected: list[int] = []
    history: list[float] = []
    for _ in range(min(k_max, X_tr.shape[1])):
        best_j, best_score = -1, -1.0
        for j in range(X_tr.shape[1]):
            if j in selected:
                continue
            cols = selected + [j]
            model = _fit_lr(X_tr[:, cols], y_tr)
            pred = model.predict(X_val[:, cols])
            m = binary_metrics(y_val, pred)
            score = m["balanced_accuracy"]
            if score > best_score:
                best_j, best_score = j, score
        selected.append(int(best_j))
        history.append(float(best_score))
    return [j + 1 for j in selected], history


def l1_order(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    Cs=(0.05, 0.1, 0.3, 1.0),
) -> tuple[list[int], float, float]:
    """L1 逻辑回归选特征：按 |系数| 排序，零系数题用单题 AUC 兜底。"""
    best_model, best_c, best_score = None, None, -1.0
    for C in Cs:
        model = LogisticRegression(
            penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=0
        ).fit(X_tr, y_tr)
        score = binary_metrics(y_val, model.predict(X_val))["balanced_accuracy"]
        if score > best_score:
            best_model, best_c, best_score = model, C, score

    coef = np.abs(best_model.coef_[0])
    auc_order = rank_items_by_auc(X_tr, y_tr)  # 1-based
    auc_rank = {item: i for i, item in enumerate(auc_order)}
    items = list(range(1, X_tr.shape[1] + 1))
    items.sort(key=lambda j: (-coef[j - 1], auc_rank.get(j, 10**6)))
    return items, float(best_c), float(best_score)


def fit_phase1_tree(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 0) -> DecisionTreeClassifier:
    """按 Phase 1 选定配置，在新划分上重训，保证与 Phase 2 方法同划分可比。"""
    tree = DecisionTreeClassifier(
        max_depth=PHASE1_TREE["max_depth"],
        min_samples_leaf=PHASE1_TREE["min_samples_leaf"],
        class_weight=PHASE1_TREE["class_weight"],
        random_state=seed,
    )
    return tree.fit(X_tr, y_tr)


def replay_phase1_tree(tree, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回每条样本的叶概率与题量（路径上不同题数）。"""
    proba = np.zeros(len(X))
    cost = np.zeros(len(X), dtype=int)
    for i, row in enumerate(X):
        guard = AnswerGuard(np.asarray(row))
        out = replay_tree(tree.tree_, guard)
        proba[i] = out["proba"][1]
        cost[i] = out["distinct_items"]
    return proba, cost


def evaluate_phase1_tree(tree, X_val, y_val, X_test, y_test) -> dict:
    """阈值在验证集选，只在测试集报告。"""
    p_val, _ = replay_phase1_tree(tree, X_val)
    thr, _ = tune_threshold(p_val, y_val)
    p_te, cost_te = replay_phase1_tree(tree, X_test)
    metrics = binary_metrics(y_test, (p_te >= thr).astype(int), p_te)
    metrics["items_mean"] = float(cost_te.mean())
    metrics["threshold"] = float(thr)
    return metrics


def bound_costs(X: np.ndarray, order: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """确定性上下界早停：返回预测、成本、原因编码。"""
    pred = np.zeros(len(X), dtype=int)
    cost = np.zeros(len(X), dtype=int)
    reason = np.zeros(len(X), dtype=int)
    for i, row in enumerate(X):
        out = bound_early_stop(np.asarray(row), order)
        pred[i] = out["label"]
        cost[i] = out["cost"]
        reason[i] = 0 if out["reason"].startswith("early") else 1
    return pred, cost, reason
