"""2-4 题小环境上的精确最优解（用于对拍一步 Greedy 的短视程度）。

ASK 的结果在完整答卷上确定，因此可以精确递归：

    V(s) = max( R(ŷ(s), y), max_j ( -1 + V(s ⊕ (j, x_j)) ) )

其中 ŷ(s) = 1[p(s) >= thr]，R 为派单规定的停止回报。γ=1，终止后没有后续价值。
本模块只服务机制验证，不参与真实策略决策。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .state import VisibleState


def _stop_reward(
    prediction: int,
    y: int,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> float:
    if prediction == 0 and y == 1:
        return -lambda_fn / p_pos
    if prediction == 1 and y == 0:
        return -lambda_fp / p_neg
    return 0.0


def exact_action_and_value(
    model,
    x,
    y: int,
    *,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
    thr: float,
    cost: float = 1.0,
):
    """返回 (最优首动作或 None, 最优值)；None 表示直接停止。"""
    arr = np.asarray(x, dtype=np.int64)
    n_items = int(arr.shape[0])
    if n_items < 1 or n_items > 8:
        raise ValueError("exact solver is limited to small environments")
    values = tuple(int(v) for v in arr)
    label = int(y)
    rewards = {
        pred: _stop_reward(pred, label, lambda_fn, lambda_fp, p_pos, p_neg) for pred in (0, 1)
    }

    def state_of(mask: int) -> VisibleState:
        m = tuple(1 if mask & (1 << i) else 0 for i in range(n_items))
        v = tuple(values[i] if m[i] else -1 for i in range(n_items))
        return VisibleState(mask=m, values=v, n_answered=sum(m))

    @lru_cache(maxsize=None)
    def value(mask: int) -> float:
        probability = model.probability(state_of(mask))
        best = rewards[int(probability >= thr)]
        for j in range(n_items):
            if mask & (1 << j):
                continue
            candidate = -cost + value(mask | (1 << j))
            if candidate > best:
                best = candidate
        return best

    best_value = value(0)
    best_action = None
    for j in range(n_items):
        if -cost + value(1 << j) == best_value:
            best_action = j + 1
            break
    return best_action, float(best_value)


def exact_value(
    model,
    x,
    y: int,
    *,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
    thr: float,
) -> float:
    return exact_action_and_value(
        model,
        x,
        y,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
        thr=thr,
    )[1]


__all__ = ["exact_action_and_value", "exact_value"]
