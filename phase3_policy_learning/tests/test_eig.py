"""EIG 对照：信息最多不等于风险最小。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.assoc import TrainAnswers
from p3.constants import N_ITEMS, UNANSWERED
from p3.eig import eig_select, entropy, expected_information_gain
from p3.state import VisibleState, empty_state


class TableModel:
    """按已答集合查表返回概率；未命中回落到先验。"""

    def __init__(self, mapping, prior=0.5) -> None:
        self.mapping = mapping
        self.prior = prior

    def _key(self, state):
        answered = tuple((i, state.values[i]) for i, m in enumerate(state.mask) if m)
        return answered

    def probability(self, state) -> float:
        return self.mapping.get(self._key(state), self.prior)

    def probabilities_batch(self, states):
        return np.array([self.probability(s) for s in states], dtype=float)


def tables() -> TrainAnswers:
    rows = np.zeros((40, N_ITEMS), dtype=np.int64)
    rows[:20, 0] = 4
    rows[20:, 0] = 0
    return TrainAnswers(rows)


def make_state(answers):
    mask = [0] * N_ITEMS
    values = [UNANSWERED] * N_ITEMS
    for item, value in answers.items():
        mask[item - 1] = 1
        values[item - 1] = value
    return VisibleState(tuple(mask), tuple(values), sum(mask))


def test_entropy_extremes():
    assert entropy(0.0) == 0.0
    assert entropy(1.0) == 0.0
    assert entropy(0.5) == pytest.approx(np.log(2))


def test_uninformative_item_has_zero_gain():
    model = TableModel({})
    gain = expected_information_gain(empty_state(), 0, 0.5, model, tables())
    assert gain == pytest.approx(0.0)


def test_informative_item_has_positive_gain():
    model = TableModel(
        {
            ((0, 4),): 0.9,
            ((0, 3),): 0.8,
            ((0, 2),): 0.7,
            ((0, 1),): 0.6,
            ((0, 0),): 0.1,
        }
    )
    gain = expected_information_gain(empty_state(), 0, 0.5, model, tables())
    assert gain > 0.0


def test_eig_selects_best_gain_and_breaks_ties_by_smallest_item():
    model = TableModel(
        {
            ((4, 0),): 0.9,
            ((4, 1),): 0.8,
            ((4, 2),): 0.7,
            ((4, 3),): 0.6,
            ((4, 4),): 0.1,
        }
    )
    assert eig_select(empty_state(), 0.5, model, tables()) == 5
    flat = TableModel({})
    assert eig_select(empty_state(), 0.5, flat, tables()) == 1


def test_eig_never_reports_answered_items():
    model = TableModel({})
    state = make_state({1: 4, 2: 0})
    assert eig_select(state, 0.5, model, tables()) == 3
