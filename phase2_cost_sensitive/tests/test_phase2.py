"""Phase 2 契约测试：状态区分、安全回放、停止语义、成本口径、约束选择。"""

from __future__ import annotations

import numpy as np
import pytest

from p2.config import N_ITEMS, N_VALUES
from p2.evaluation import apply_stop, select_constrained, sweep_fixed_k
from p2.partial_response_model import (
    PartialResponseModel,
    mask_matrix,
    state_matrix,
)
from p2.question_selector import AssociationTables, ExpectedInfoGainSelector
from p2.simulator import DynamicPolicy, run_episode
from p2.stopping_policy import StoppingRule

from scl90ml.replay import AnswerGuard
from scl90ml.splits import stratified_group_split


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 300
    X = rng.integers(0, N_VALUES, size=(n, N_ITEMS))
    # 让总分与标签相关，避免模型退化为常数
    y = (X[:, :30].sum(axis=1) >= 45).astype(int)
    return X, y


@pytest.fixture(scope="module")
def fitted(data):
    X, y = data
    model = PartialResponseModel(seed=1, n_draws=1, max_iter=40, max_leaf_nodes=15)
    model.fit(X, y)
    tables = AssociationTables(X)
    return model, tables, ExpectedInfoGainSelector(tables, pool=8)


def test_unanswered_is_nan_not_zero():
    v = PartialResponseModel().state_vector({0: 0, 5: 3})
    assert np.isnan(v[1])
    assert v[0] == 0.0 and v[5] == 3.0
    Z = state_matrix({0: 2}, [1], list(range(N_VALUES)))
    assert np.isnan(Z).any()


def test_mask_matrix_keeps_only_masked_columns():
    X = np.arange(20, dtype=float).reshape(2, 10)
    Z = mask_matrix(X, np.random.default_rng(0), levels=(3,))
    for row in Z:
        assert np.isnan(row).sum() == 7
        assert (~np.isnan(row)).sum() == 3


def test_unanswered_answer_cannot_be_read():
    guard = AnswerGuard(np.array([1, 2, 3]))
    with pytest.raises(PermissionError):
        guard.get(1)


def test_episode_never_repeats_and_respects_budget(fitted, data):
    model, _, selector = fitted
    X, _ = data
    policy = DynamicPolicy(model, selector, StoppingRule("dynamic", 4))
    out = run_episode(policy, X[0], item_limit=10)
    assert len(out["items"]) == len(set(out["items"]))
    assert out["cost"] == 4


def test_stop_rule_short_circuits_at_high_probability():
    rule = StoppingRule("dynamic", 20, hi=0.8, lo=0.2)
    assert rule.decide(0.9, 0) == ("STOP", 1)
    assert rule.decide(0.1, 0) == ("STOP", 0)
    assert rule.decide(0.5, 3) == ("ASK", None)
    assert rule.decide(0.5, 20) == ("STOP", 1)


def test_apply_stop_cost_matches_fixed_k():
    PS = np.full((5, 11), 0.5)
    cost, pred = apply_stop(PS, StoppingRule("dynamic", 6))
    assert (cost == 6).all()
    assert (pred == 1).all()


def test_select_constrained_rejects_infeasible_rows():
    rows = [
        {"recall": 0.90, "specificity": 0.60, "cost_mean": 5.0},
        {"recall": 0.80, "specificity": 0.95, "cost_mean": 4.0},
    ]
    assert select_constrained(rows, 0.90, 0.80) is None
    ok = rows + [{"recall": 0.95, "specificity": 0.85, "cost_mean": 9.0}]
    pick = select_constrained(ok, 0.90, 0.80)
    assert pick["cost_mean"] == 9.0


def test_fixed_k_rows_have_constant_cost():
    PS = np.random.default_rng(0).random((50, 11))
    y = (PS[:, 5] > 0.5).astype(int)
    rows = sweep_fixed_k(PS, y, [3, 5])
    assert all(r["cost_mean"] == r["k"] for r in rows)


def test_split_groups_do_not_cross_sets():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(40), 5)
    y = np.repeat(rng.integers(0, 2, 40), 5)
    names = stratified_group_split(y, groups, seed=11)
    for g in np.unique(groups):
        assert len(np.unique(names[groups == g])) == 1


def test_same_seed_same_split():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(30), 4)
    y = np.repeat(rng.integers(0, 2, 30), 4)
    a = stratified_group_split(y, groups, seed=99)
    b = stratified_group_split(y, groups, seed=99)
    assert np.array_equal(a, b)
