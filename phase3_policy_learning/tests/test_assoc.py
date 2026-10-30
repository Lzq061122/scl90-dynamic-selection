"""train-only 两两条件分布 q_train(k|s,j) 的构造与性质（机制 10 的数据面）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.assoc import TrainAnswers
from p3.constants import N_ITEMS, UNANSWERED
from p3.state import VisibleState, empty_state


def make_state(answers: dict[int, int], n_items: int = N_ITEMS) -> VisibleState:
    mask = [0] * n_items
    values = [UNANSWERED] * n_items
    for item, value in answers.items():
        mask[item - 1] = 1
        values[item - 1] = value
    return VisibleState(tuple(mask), tuple(values), sum(mask))


def patterned_rows():
    """题 1 与题 2 强相关，题 3 独立，其余恒 0。"""
    rows = []
    for _ in range(30):
        rows.append([4, 4, 0])
        rows.append([0, 0, 0])
    for _ in range(10):
        rows.append([4, 0, 2])
        rows.append([0, 4, 2])
    X = np.zeros((len(rows), N_ITEMS), dtype=np.int64)
    X[:, :3] = np.array(rows, dtype=np.int64)
    return X


def test_q_rows_are_distributions():
    tables = TrainAnswers(patterned_rows())
    state = empty_state()
    for item in range(N_ITEMS):
        q = tables.q_for(state, item)
        assert q.shape == (5,)
        assert np.all(q >= 0)
        assert q.sum() == pytest.approx(1.0)


def test_q_without_answers_equals_marginal():
    tables = TrainAnswers(patterned_rows())
    state = empty_state()
    marginal = tables.marginal()
    for item in (0, 1, 2, 50):
        np.testing.assert_allclose(tables.q_for(state, item), marginal[item], atol=1e-9)


def test_answering_item_one_shifts_beliefs_about_item_two():
    tables = TrainAnswers(patterned_rows())
    before = tables.q_for(empty_state(), 1)
    after = tables.q_for(make_state({1: 4}), 1)
    assert after[4] > before[4] + 0.2
    assert after[4] > after[0]


def test_q_depends_only_on_training_answers():
    train = TrainAnswers(patterned_rows())
    other = patterned_rows()
    other[:, :3] = 3 - other[:, :3]  # 完全不同的评估分布
    state = make_state({1: 4})
    np.testing.assert_allclose(train.q_for(state, 1), TrainAnswers(patterned_rows()).q_for(state, 1))


def test_q_ignores_labels_by_construction():
    tables = TrainAnswers(patterned_rows())
    assert not hasattr(tables, "y")
    with pytest.raises(TypeError):
        TrainAnswers(patterned_rows(), y=np.zeros(len(patterned_rows())))


def test_q_matrix_marks_answered_items_as_zero():
    tables = TrainAnswers(patterned_rows())
    state = make_state({1: 4, 2: 0})
    Q = tables.q_matrix(state)
    assert Q.shape == (N_ITEMS, 5)
    assert np.all(Q[0] == 0)
    assert np.all(Q[1] == 0)
    assert Q[2].sum() == pytest.approx(1.0)
