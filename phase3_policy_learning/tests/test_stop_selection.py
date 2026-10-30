"""约束式停止工作点选择：召回/特异下最省题，而不是平均奖励最优。

`select_constrained` 只做纯计算：给定已算好的前缀概率矩阵与标签，
在网格上枚举停止器，先过滤可行性，再按 (mean_asks, -mean_reward) 取最小。
"""

from __future__ import annotations

import numpy as np
import pytest

from p3.constants import STOP_HI_GRID, STOP_LO_GRID, STOP_THR_GRID
from p3.stop_selection import select_constrained


def make_matrix(rows):
    return np.asarray(rows, dtype=float)


def labels_for(n_pos: int, n_neg: int):
    return np.array([1] * n_pos + [0] * n_neg, dtype=np.int64)


def test_returns_feasible_cheapest_workpoint():
    # 3 列前缀：第 0 列先验、第 1 列已足够分离、第 2 列不变。
    probs = make_matrix(
        [[0.5, 0.95, 0.95], [0.5, 0.90, 0.90], [0.5, 0.05, 0.05], [0.5, 0.10, 0.10]]
    )
    labels = labels_for(2, 2)
    fit = select_constrained(probs, labels, budget=2, min_recall=1.0, min_specificity=1.0)
    assert fit.status == "ok"
    assert fit.policy.max_items == 2
    assert fit.inner["mean_asks"] == pytest.approx(1.0)
    assert fit.inner["recall"] == pytest.approx(1.0)
    assert fit.inner["specificity"] == pytest.approx(1.0)


def test_infeasible_grid_is_reported_not_silently_relaxed():
    # 阳阴概率完全相同，任何阈值都必然错一半，约束不可满足。
    probs = make_matrix([[0.50, 0.50], [0.50, 0.50], [0.50, 0.50], [0.50, 0.50]])
    labels = labels_for(2, 2)
    fit = select_constrained(probs, labels, budget=1, min_recall=0.99, min_specificity=0.99)
    assert fit.status == "infeasible"
    assert fit.policy is None
    assert fit.inner is None


def test_constraints_beat_raw_reward_maximum():
    # 立即停止（0 题）在奖励上更好（省 1 题），但召回为 0，必须被排除。
    probs = make_matrix([[0.5, 0.95], [0.5, 0.92], [0.5, 0.08], [0.5, 0.02]])
    labels = labels_for(2, 2)
    fit = select_constrained(
        probs,
        labels,
        budget=1,
        min_recall=0.99,
        min_specificity=0.99,
        lambda_fn=1.0,
        lambda_fp=1.0,
        p_pos=0.5,
        p_neg=0.5,
    )
    assert fit.status == "ok"
    assert fit.inner["mean_asks"] == pytest.approx(1.0)


def test_uses_the_full_published_grid_by_default():
    probs = make_matrix([[0.5, 0.9], [0.5, 0.1]])
    labels = labels_for(1, 1)
    fit = select_constrained(probs, labels, budget=1, min_recall=0.99, min_specificity=0.99)
    assert fit.grid_size == len(STOP_HI_GRID) * len(STOP_LO_GRID) * len(STOP_THR_GRID)
    assert fit.constraints["min_recall"] == pytest.approx(0.99)


def test_records_evaluated_configurations_are_not_reused_as_asks():
    probs = make_matrix([[0.5, 0.9], [0.5, 0.1]])
    labels = labels_for(1, 1)
    fit = select_constrained(probs, labels, budget=1, min_recall=0.99, min_specificity=0.99)
    assert fit.inner["evaluations"] == fit.grid_size


def test_min_items_forces_a_costlier_workpoint():
    # 第 0 列即可分离：min_items=0 会 0 题停止，min_items=1 必须至少问一题。
    probs = make_matrix([[0.99, 0.99], [0.01, 0.01]])
    labels = labels_for(1, 1)
    zero = select_constrained(probs, labels, budget=2, min_recall=0.99, min_specificity=0.99)
    one = select_constrained(
        probs, labels, budget=2, min_recall=0.99, min_specificity=0.99, min_items=1
    )
    assert zero.policy.min_items == 0
    assert zero.inner["mean_asks"] == pytest.approx(0.0)
    assert one.status == "ok"
    assert one.policy.min_items == 1
    assert one.inner["mean_asks"] >= 1.0
    assert one.constraints["min_items"] == 1
