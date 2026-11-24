"""选题与停止选参测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c.config import N_ITEMS  # noqa: E402
from p3c.engine import StopRule, apply_stop  # noqa: E402
from p3c.orders import (  # noqa: E402
    AssociationTables,
    EigSelector,
    fixed_plan,
    greedy_order,
    l1_order,
    natural_order,
    random_orders,
)


class ConstModel:
    def __init__(self, p=0.5):
        self.p = p

    def predict_masked(self, Z):
        return np.full(np.asarray(Z).shape[0], self.p)


def test_fixed_plan_is_one_based_to_zero_based():
    plan = fixed_plan([2, 5, 7], 4, 3)
    assert plan.shape == (4, 3)
    assert plan[0].tolist() == [1, 4, 6]
    assert (plan == plan[0]).all()


def test_fixed_plan_rejects_short_order():
    with pytest.raises(ValueError):
        fixed_plan([1, 2], 3, 5)


def test_random_orders_are_permutations_and_differ():
    out = random_orders(5, 10, seed=7)
    assert out.shape == (5, 10)
    for row in out:
        assert len(set(row.tolist())) == 10
        assert row.min() >= 0 and row.max() < N_ITEMS
    assert len({tuple(r) for r in out.tolist()}) == 5


def test_l1_order_covers_all_items_once():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, (200, N_ITEMS)).astype(float)
    y = (X[:, :10].sum(axis=1) > 15).astype(int)
    order, C = l1_order(X[:150], y[:150], X[150:], y[150:])
    assert sorted(order) == list(range(1, N_ITEMS + 1))
    assert C > 0


def test_greedy_order_is_unique_and_train_only():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 5, (120, N_ITEMS)).astype(float)
    y = (X[:, :8].sum(axis=1) > 12).astype(int)
    order, hist = greedy_order(X, y, k_max=5, seed=3)
    assert len(order) == 5
    assert len(set(order)) == 5
    assert len(hist) == 5
    assert all(0 <= h <= 1 for h in hist)


def test_association_tables_condition_normalised():
    rng = np.random.default_rng(2)
    X = rng.integers(0, 5, (500, N_ITEMS))
    t = AssociationTables(X)
    assert np.allclose(t.marginal.sum(axis=1), 1.0)
    for j, k in ((0, 1), (5, 20), (80, 3)):
        for b in range(5):
            if t.joint[j, k].sum(axis=0)[b] > 0:
                assert t.cond[j, k, b].sum() == pytest.approx(1.0)
    assert np.allclose(np.diag(t.mi), 0.0)


def test_eig_selector_picks_unasked_item_and_is_deterministic():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 5, (300, N_ITEMS))
    t = AssociationTables(X)
    sel = EigSelector(t, pool=10)
    model = ConstModel(0.4)
    Z = np.full((2, N_ITEMS), np.nan)
    asked = np.zeros((2, N_ITEMS), dtype=bool)
    asked[:, [0, 1, 2]] = True
    Z[:, [0, 1, 2]] = 2.0
    a = sel.select(model, Z, asked, np.array([0.4, 0.4]))
    b = sel.select(model, Z, asked, np.array([0.4, 0.4]))
    assert np.array_equal(a, b)
    assert not asked[0, a[0]]
    assert a[0] >= 0


def test_operating_point_selection_prefers_min_cost_feasible():
    from p3c.pipeline import select_operating_point

    rng = np.random.default_rng(4)
    n = 400
    y = rng.integers(0, 2, n)
    PS = np.full((n, 41), 0.4)
    # 让预算 5 时就已经线性可分
    PS[:, 5] = np.where(y == 1, 0.9, 0.1)
    for k in range(5, 41):
        PS[:, k] = PS[:, 5]
    op = select_operating_point(PS, y, "S0")
    assert op["max_items"] == 5
    assert op["selection_reason"] == "feasible_min_cost"


def test_rule_roundtrip():
    from p3c.pipeline import rule_from_row

    row = {"mode": "S3", "max_items": 20, "min_items": 2, "hi": 0.6, "lo": 0.05, "thr": 0.35}
    rule = rule_from_row(row)
    assert isinstance(rule, StopRule)
    assert rule.max_items == 20 and rule.min_items == 2
    assert rule.hi == 0.6 and rule.thr == 0.35


def test_threshold_only_selection_respects_floor():
    from p3c.pipeline import select_threshold_only

    n = 400
    y = np.concatenate([np.ones(200, dtype=int), np.zeros(200, dtype=int)])
    PS = np.full((n, 6), 0.5)
    PS[:200, 5] = 0.9  # 阳性高分
    PS[200:, 5] = 0.2  # 阴性低分
    op = select_threshold_only(PS, y, 5)
    assert 0.2 < op["thr"] <= 0.9
    assert op["recall"] == pytest.approx(1.0)
    assert op["specificity"] == pytest.approx(1.0)
