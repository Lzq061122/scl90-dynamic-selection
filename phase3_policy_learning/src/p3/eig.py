"""信息增益（EIG）选题：作为与风险 Greedy 并列的对照策略。

EIG 只降低分类熵，不知道漏报与误报的代价差异，因此"信息最多"未必"风险最小"。
两者共用同一个预测器、同一个 q 近似与同一个共同停止器。
"""

from __future__ import annotations

import numpy as np

from .assoc import TrainAnswers


def entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def expected_information_gain(state, item: int, p: float, model, tables: TrainAnswers) -> float:
    """item 为 0-based。"""
    q = tables.q_for(state, item)
    successors = [state.with_answer(item + 1, k) for k in range(5)]
    probs = np.asarray(model.probabilities_batch(successors), dtype=float)
    conditional = float(sum(q[k] * entropy(float(probs[k])) for k in range(5)))
    return entropy(p) - conditional


def eig_select(state, p: float, model, tables: TrainAnswers) -> int:
    """返回 1-based 题号，并列取最小题号。"""
    n_items = len(state.mask)
    best_item = None
    best_gain = -np.inf
    for j in range(n_items):
        if state.mask[j]:
            continue
        gain = expected_information_gain(state, j, p, model, tables)
        if gain > best_gain:
            best_gain = gain
            best_item = j + 1
    if best_item is None:
        raise ValueError("no unanswered item left")
    return best_item


__all__ = ["eig_select", "entropy", "expected_information_gain"]
