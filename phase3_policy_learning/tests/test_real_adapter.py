"""Real-input adapter: action mapping, rewards and the frozen replay plan."""

from __future__ import annotations

import numpy as np
import pytest

from p3.approx import ID_STOP_NEG, ID_STOP_POS, Budget
from p3.real_adapter import (
    CHECK_MAX_ASKS,
    CHECK_MAX_EPISODES,
    CHECK_MAX_GRADIENTS,
    CHECK_MAX_TRANSITIONS,
    LONG_PLAN_ASKS,
    SHORT_PLAN_ASKS,
    action_for_item,
    case_from_values,
    check_budget,
    is_stop_action,
    item_for_action,
    plan_for_position,
    reward_for_stop,
    stop_choice,
)


def test_item_and_action_ids_are_one_to_one_only_for_questions() -> None:
    assert action_for_item(1) == 0
    assert action_for_item(90) == ID_STOP_POS - 1
    assert item_for_action(0) == 1
    assert item_for_action(ID_STOP_POS - 1) == 90
    assert item_for_action(ID_STOP_POS) is None
    assert item_for_action(ID_STOP_NEG) is None
    assert is_stop_action(ID_STOP_POS) and is_stop_action(ID_STOP_NEG)
    assert not is_stop_action(0)
    for bad in (0, 91, 92, -1):
        with pytest.raises(ValueError):
            action_for_item(bad)


def test_stop_choice_alternates_starting_with_positive() -> None:
    choices = [stop_choice(i) for i in range(6)]
    assert choices == ["pos", "neg", "pos", "neg", "pos", "neg"]


def test_reward_for_stop_matches_the_frozen_formula() -> None:
    assert reward_for_stop(1, 1, 1.0, 1.0, 0.4, 0.6) == 0.0
    assert reward_for_stop(0, 0, 1.0, 1.0, 0.4, 0.6) == 0.0
    fn = reward_for_stop(0, 1, 2.0, 1.0, 0.4, 0.6)
    assert fn == pytest.approx(-2.0 / 0.4)
    fp = reward_for_stop(1, 0, 2.0, 1.0, 0.4, 0.6)
    assert fp == pytest.approx(-1.0 / 0.6)
    other = reward_for_stop(0, 1, 3.0, 1.0, 0.4, 0.6)
    assert other == pytest.approx(-3.0 / 0.4)
    assert other != fn


def test_correct_stop_never_pays_and_never_depends_on_next_mask() -> None:
    for label in (0, 1):
        assert reward_for_stop(label, label, 1.0, 1.0, 0.25, 0.75) == 0.0


def test_zero_score_and_unanswered_are_distinguishable_before_reveal() -> None:
    values = np.zeros(90, dtype=np.int64)
    values[1] = 3
    case = case_from_values(values, index=7)
    assert not case.state.is_answered(1)
    revealed = case.state.with_answer(1, int(values[0]))
    assert revealed.is_answered(1)
    assert revealed.values[0] == 0
    blank = case.state
    assert blank.values[0] == -1
    assert revealed.values[0] != blank.values[0]


def test_check_budget_caps_the_four_counters_independently() -> None:
    budget = check_budget()
    assert (budget.max_episodes, budget.max_asks, budget.max_transitions) == (
        CHECK_MAX_EPISODES,
        CHECK_MAX_ASKS,
        CHECK_MAX_TRANSITIONS,
    )
    assert budget.max_gradients == CHECK_MAX_GRADIENTS == 0
    assert budget.may_update() is False
    assert budget.stopped_by == "gradients"
    assert budget.gradients == 0


def test_check_budget_stops_on_transitions_before_wall() -> None:
    budget = Budget(
        max_episodes=32,
        max_asks=1280,
        max_transitions=2,
        max_gradients=None,
        wall_seconds=10_000.0,
    )
    for _ in range(2):
        assert budget.check() is True
        budget.charge_transition()
    assert budget.stopped_by is None
    assert budget.check() is False
    assert budget.stopped_by == "transitions"


def test_replay_plan_is_three_then_forty_asks() -> None:
    assert [plan_for_position(i) for i in range(16)] == [SHORT_PLAN_ASKS] * 16
    assert [plan_for_position(i) for i in range(16, 32)] == [LONG_PLAN_ASKS] * 16
    assert (SHORT_PLAN_ASKS, LONG_PLAN_ASKS) == (3, 40)
