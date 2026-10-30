"""动态风险 Greedy：每步重算、并列取最小题号、U≤0 不获得停止权（机制 10）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.assoc import TrainAnswers
from p3.constants import N_ITEMS, UNANSWERED
from p3.greedy import dynamic_risk_greedy, loss_at, utility
from p3.state import VisibleState, empty_state


class LinearModel:
    """p = clip(0.5 + Σ w_i v_i)，用于构造可区分的选择差异。"""

    def __init__(self, weights) -> None:
        self.w = np.zeros(N_ITEMS)
        self.w[: len(weights)] = weights

    def _p(self, state: VisibleState) -> float:
        values = np.array(
            [v if v != UNANSWERED else 0.0 for v in state.values], dtype=float
        )
        return float(np.clip(0.5 + float(self.w @ values), 0.0, 1.0))

    def probability(self, state: VisibleState) -> float:
        return self._p(state)

    def probabilities_batch(self, states):
        return np.array([self._p(s) for s in states], dtype=float)


def make_state(answers: dict[int, int]) -> VisibleState:
    mask = [0] * N_ITEMS
    values = [UNANSWERED] * N_ITEMS
    for item, value in answers.items():
        mask[item - 1] = 1
        values[item - 1] = value
    return VisibleState(tuple(mask), tuple(values), sum(mask))


def simple_tables() -> TrainAnswers:
    rows = []
    for _ in range(50):
        row = np.zeros(90, dtype=np.int64)
        row[0] = 4
        row[1] = 0
        rows.append(row)
        row = np.zeros(90, dtype=np.int64)
        row[0] = 4
        row[1] = 4
        rows.append(row)
    return TrainAnswers(np.array(rows, dtype=np.int64))


def test_loss_at_prefers_the_cheaper_error():
    assert loss_at(0.0, c_fn=2.0, c_fp=1.0) == pytest.approx(0.0)
    assert loss_at(1.0, c_fn=2.0, c_fp=1.0) == pytest.approx(0.0)
    assert loss_at(0.5, c_fn=2.0, c_fp=2.0) == pytest.approx(1.0)
    assert loss_at(0.2, c_fn=1.0, c_fp=4.0) == pytest.approx(0.2)
    assert loss_at(0.8, c_fn=1.0, c_fp=1.0) == pytest.approx(0.2)


def test_utility_subtracts_ask_cost_and_expected_risk():
    model = LinearModel([0.0])
    tables = simple_tables()
    state = empty_state()
    p = model.probability(state)
    choice, details = dynamic_risk_greedy(
        state, p, model, tables, c_fn=1.0, c_fp=1.0, return_details=True
    )
    item = choice
    assert 1 <= item <= N_ITEMS
    assert details["loss_now"] == pytest.approx(loss_at(p, 1.0, 1.0))
    assert details["utilities"][item - 1] == pytest.approx(
        details["loss_now"] - details["expected_loss"][item - 1] - 1.0
    )


def test_ties_break_toward_the_smallest_item():
    model = LinearModel([0.0])
    tables = simple_tables()
    choice = dynamic_risk_greedy(empty_state(), 0.5, model, tables, c_fn=1.0, c_fp=1.0)
    assert choice == 1


def test_answered_items_are_never_selected():
    model = LinearModel([0.0])
    tables = simple_tables()
    state = make_state({1: 4, 2: 0})
    for _ in range(5):
        choice = dynamic_risk_greedy(state, 0.5, model, tables, c_fn=1.0, c_fp=1.0)
        assert choice not in (1, 2)


def test_choice_recomputes_from_the_current_state():
    tables = simple_tables()
    flat = LinearModel([0.0])
    sensitive = LinearModel([0.0, 0.5])  # 只有题 2 的答案改变概率
    first = dynamic_risk_greedy(empty_state(), 0.5, flat, tables, c_fn=1.0, c_fp=1.0)
    after = make_state({2: 4})
    p_after = sensitive.probability(after)
    second = dynamic_risk_greedy(after, p_after, sensitive, tables, c_fn=1.0, c_fp=1.0)
    assert second != 2


def test_negative_utility_does_not_grant_stop():
    """停止权只属于共同停止器：U 全为负时策略仍必须给出一个题号。"""
    model = LinearModel([0.0])
    tables = simple_tables()
    choice, details = dynamic_risk_greedy(
        empty_state(), 0.5, model, tables, c_fn=100.0, c_fp=100.0, return_details=True
    )
    assert 1 <= choice <= N_ITEMS
    assert max(details["utilities"]) <= 0.0


def test_utility_is_monotone_in_expected_loss():
    model = LinearModel([0.0])
    tables = simple_tables()
    state = empty_state()
    p = 0.4
    _, details = dynamic_risk_greedy(
        state, p, model, tables, c_fn=1.0, c_fp=1.0, return_details=True
    )
    best = int(np.argmax(details["utilities"]))
    expected = details["loss_now"] - details["expected_loss"][best] - 1.0
    assert utility(details["loss_now"], details["expected_loss"][best]) == pytest.approx(expected)
    assert float(np.max(details["utilities"])) == pytest.approx(expected)
