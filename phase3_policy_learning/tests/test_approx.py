"""Encoding, action mask and the first-limit budget of the approximation entry."""

from __future__ import annotations

import numpy as np
import pytest

from p3 import approx
from p3.state import VisibleState, empty_state


def state_with(values: dict[int, int]) -> VisibleState:
    mask = [0] * 90
    vals = [-1] * 90
    for item, value in values.items():
        mask[item - 1] = 1
        vals[item - 1] = value
    return VisibleState(mask=tuple(mask), values=tuple(vals), n_answered=len(values))


def test_zero_score_and_unanswered_are_different_encodings() -> None:
    answered_zero = approx.encode_state(state_with({1: 0}))
    unanswered = approx.encode_state(empty_state(90))
    assert answered_zero.shape == (approx.STATE_DIM,)
    assert answered_zero[0] == 1.0 and unanswered[0] == 0.0
    assert answered_zero[90] == 0.0 and unanswered[90] == 0.0
    assert not np.array_equal(answered_zero, unanswered)


def test_scores_are_divided_by_the_maximum_answer() -> None:
    encoded = approx.encode_state(state_with({1: 4, 2: 2}))
    assert encoded[90] == pytest.approx(1.0)
    assert encoded[91] == pytest.approx(0.5)
    assert encoded[92] == pytest.approx(0.0)


def test_action_mask_hides_answered_items_and_everything_after_the_budget() -> None:
    state = state_with({1: 3})
    mask = approx.action_mask(state, budget=40)
    assert mask.shape == (approx.N_ACTIONS,)
    assert not mask[0]
    assert mask[1] and mask[89]
    assert mask[approx.ID_STOP_POS] and mask[approx.ID_STOP_NEG]

    full = state_with({i: 1 for i in range(1, 41)})
    tight = approx.action_mask(full, budget=40)
    assert not tight[:90].any()
    assert tight[approx.ID_STOP_POS] and tight[approx.ID_STOP_NEG]


def test_action_mask_restricts_the_probe_to_its_three_items() -> None:
    state = empty_state(90)
    mask = approx.action_mask(state, allowed_items=(1, 2, 3), budget=40)
    assert list(np.flatnonzero(mask[:90])) == [0, 1, 2]
    assert mask[approx.ID_STOP_POS] and mask[approx.ID_STOP_NEG]


def test_budget_stops_at_the_first_limit_and_keeps_counters() -> None:
    budget = approx.Budget(max_episodes=2, max_asks=100, wall_seconds=1000.0)
    assert budget.check()
    budget.charge_episode()
    budget.charge_episode()
    assert not budget.check()
    assert budget.stopped_by == "episodes"

    asks = approx.Budget(max_episodes=10, max_asks=1, wall_seconds=1000.0)
    asks.charge_ask()
    assert not asks.check() and asks.stopped_by == "asks"

    timed = approx.Budget(max_episodes=10, max_asks=10, wall_seconds=0.0)
    assert not timed.check() and timed.stopped_by == "wall"


def test_budget_never_resets_a_reached_limit() -> None:
    budget = approx.Budget(max_episodes=1, max_asks=10, wall_seconds=1000.0)
    budget.charge_episode()
    assert not budget.check()
    budget.stop("episodes")
    assert budget.episodes == 1 and budget.stopped_by == "episodes"
