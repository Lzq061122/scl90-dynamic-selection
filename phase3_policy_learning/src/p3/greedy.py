"""真正动态的风险 Greedy 选题。

每个状态重新计算当前损失与每个候选题的后继期望损失：

    L(s)      = min(C_FN·p(s), C_FP·(1-p(s)))
    U(j|s)    = L(s) - Σ_k q_train(k|s,j)·L(s⊕(j,k)) - 1
    选 argmax U，并列取最小题号

策略不因 U ≤ 0 获得停止权——停止只由共同停止器决定。
"""

from __future__ import annotations

import numpy as np

from .assoc import TrainAnswers


def loss_at(p: float, c_fn: float, c_fp: float) -> float:
    return min(c_fn * p, c_fp * (1.0 - p))


def utility(loss_now: float, expected_loss: float) -> float:
    return loss_now - expected_loss - 1.0


def dynamic_risk_greedy(
    state,
    p: float,
    model,
    tables: TrainAnswers,
    *,
    c_fn: float,
    c_fp: float,
    return_details: bool = False,
):
    """返回下一个题号（1-based）；`return_details` 时附带中间量用于审计。"""
    n_items = len(state.mask)
    available = [j for j in range(n_items) if not state.mask[j]]
    if not available:
        raise ValueError("no unanswered item left")

    loss_now = loss_at(p, c_fn, c_fp)
    q_matrix = tables.q_matrix(state)

    successors = []
    index = []
    for j in available:
        for k in range(5):
            successors.append(state.with_answer(j + 1, k))
            index.append((j, k))
    probs = np.asarray(model.probabilities_batch(successors), dtype=float)
    if probs.shape[0] != len(successors):
        raise ValueError("model returned a wrong number of probabilities")

    expected_loss = np.zeros(n_items, dtype=float)
    for (j, k), p_jk in zip(index, probs):
        expected_loss[j] += float(q_matrix[j, k]) * loss_at(float(p_jk), c_fn, c_fp)

    utilities = np.full(n_items, -np.inf, dtype=float)
    for j in available:
        utilities[j] = utility(loss_now, expected_loss[j])

    best = int(np.argmax(utilities))
    if not np.isfinite(utilities[best]):
        raise ValueError("no finite utility candidate")

    if return_details:
        return best + 1, {
            "loss_now": loss_now,
            "expected_loss": expected_loss,
            "utilities": utilities,
            "losses_successor": [loss_at(float(v), c_fn, c_fp) for v in probs],
        }
    return best + 1


__all__ = ["dynamic_risk_greedy", "loss_at", "utility"]
