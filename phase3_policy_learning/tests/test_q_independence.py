"""q(k|s,j) 的合成边界核对：独立性、确定性关联、0/未答、平滑与归一。

反例来自审查 `Q_INDEPENDENCE_f1a462d.json`：两题严格独立、目标边际 0.8/0.2 时，
旧的连乘实现（`q_for_product`）在观察无关题后给出约 0.941，属额外强化先验。
新的 `q_for` 按 p2 的「top-k 已答项条件分布平均」合并，独立题必须保持边际。
"""

from __future__ import annotations

import numpy as np
import pytest

from p3.assoc import TrainAnswers
from p3.state import VisibleState, empty_state


def _state(values, n_items=None):
    n = len(values) if n_items is None else n_items
    mask = tuple(0 if v < 0 else 1 for v in values)
    filled = tuple(v if v >= 0 else -1 for v in values)
    return VisibleState(mask=mask, values=filled, n_answered=sum(mask))


def _independent_table():
    rows = [[0, 0]] * 40 + [[0, 1]] * 10 + [[1, 0]] * 40 + [[1, 1]] * 10
    return TrainAnswers(np.array(rows, dtype=int))


def test_independent_column_keeps_the_marginal_after_an_irrelevant_answer():
    tables = _independent_table()
    state = _state([0, -1])
    q = tables.q_for(state, 1)
    assert q == pytest.approx([0.8, 0.2, 0.0, 0.0, 0.0], abs=1e-9)


def test_legacy_product_form_is_still_available_and_reproduces_the_bias():
    tables = _independent_table()
    state = _state([0, -1])
    legacy = tables.q_for_product(state, 1)
    assert legacy[0] == pytest.approx(0.9411758477427224, abs=1e-9)
    assert legacy[1] == pytest.approx(0.05882415224845397, abs=1e-9)


def test_no_answer_returns_the_marginal_exactly():
    tables = _independent_table()
    q = tables.q_for(empty_state(2), 1)
    assert q == pytest.approx(tables.marginal()[1], abs=1e-12)


def test_perfectly_associated_item_collapses_onto_the_observed_value():
    rows = [[v, v] for v in range(5) for _ in range(6)]
    tables = TrainAnswers(np.array(rows, dtype=int))
    q = tables.q_for(_state([3, -1]), 1)
    assert q[3] == pytest.approx(1.0, abs=1e-9)
    assert q.sum() == pytest.approx(1.0, abs=1e-12)


def test_conditioning_on_a_contradicting_answer_still_normalises():
    rows = [[0, 0]] * 8 + [[0, 1]] * 2 + [[1, 0]] * 2 + [[1, 1]] * 8
    tables = TrainAnswers(np.array(rows, dtype=int))
    q = tables.q_for(_state([1, -1]), 1)
    assert q[0] == pytest.approx(0.2, abs=1e-9)
    assert q[1] == pytest.approx(0.8, abs=1e-9)


def test_mean_over_up_to_three_most_informative_answers():
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 5, size=(400, 5))
    rows[:, 4] = (rows[:, 3] + rows[:, 2]) % 5
    tables = TrainAnswers(rows)
    state = _state([1, 2, 0, 3, -1])
    picked = tables.conditioning_items(4, [0, 1, 2, 3])
    assert len(picked) == 3
    manual = np.zeros(5)
    for i in picked:
        manual += tables.condition(4, i, int(state.values[i]))
    manual /= float(len(picked))
    manual /= manual.sum()
    assert tables.q_for(state, 4) == pytest.approx(manual, abs=1e-12)


def test_zero_answer_and_unanswered_are_different_states():
    rows = [[0, 0]] * 4 + [[0, 1]] * 24 + [[1, 2]] * 8 + [[1, 3]] * 8 + [[1, 4]] * 8
    tables = TrainAnswers(np.array(rows, dtype=int))
    answered_zero = tables.q_for(_state([0, -1]), 1)
    unanswered = tables.q_for(_state([-1, -1]), 1)
    assert not np.allclose(answered_zero, unanswered)


def test_sparse_table_never_returns_nan_or_negative_weights():
    rows = [[0, 0]] * 3 + [[0, 1]] * 1 + [[1, 0]] * 1 + [[1, 1]] * 1
    tables = TrainAnswers(np.array(rows, dtype=int))
    q = tables.q_for(_state([1, -1]), 1)
    assert np.all(np.isfinite(q))
    assert np.all(q >= 0.0)
    assert q.sum() == pytest.approx(1.0, abs=1e-12)


def test_q_matrix_blanks_answered_rows():
    tables = _independent_table()
    state = _state([0, -1])
    matrix = tables.q_matrix(state)
    assert matrix[0].sum() == pytest.approx(0.0)
    assert matrix[1].sum() == pytest.approx(1.0, abs=1e-12)


def test_ties_in_mutual_information_pick_the_lower_item_index():
    rows = [[v, v, v] for v in range(5) for _ in range(6)]
    tables = TrainAnswers(np.array(rows, dtype=int))
    picked = tables.conditioning_items(2, [1, 0])
    assert set(picked) == {0, 1}
    assert picked[0] == 0
