"""回放环境的可见性、计费与非法动作测试（机制 1/2/3）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.constants import N_ITEMS, UNANSWERED
from p3.env import Action, ActionError, ReplayEnv
from p3.state import empty_state


def make_env(values=None, y=0, **kwargs):
    x = np.array(values if values is not None else [0] * N_ITEMS, dtype=np.int64)
    return ReplayEnv(x, y, **kwargs)


def test_zero_score_and_unanswered_are_distinguishable():
    env = make_env([0] * N_ITEMS)
    state = env.reset()
    assert state.values[0] == UNANSWERED
    assert state.mask[0] == 0

    result = env.step(Action.ask(1))
    assert result.state.values[0] == 0
    assert result.state.mask[0] == 1
    assert result.state.n_answered == 1
    assert state.values[0] == UNANSWERED  # 旧快照不可被就地修改


def test_ask_reveals_exactly_one_item_and_costs_one():
    env = make_env([3, 4, 1] + [0] * (N_ITEMS - 3))
    before = env.state
    result = env.step(Action.ask(2))
    after = result.state
    assert after.n_answered - before.n_answered == 1
    assert sum(after.mask) - sum(before.mask) == 1
    assert after.values[1] == 4
    assert [i for i, m in enumerate(after.mask) if m] == [after.mask.index(1)]
    assert result.reward == -1.0
    assert result.done is False
    assert result.prediction is None


@pytest.mark.parametrize(
    "bad",
    [
        Action.ask(0),
        Action.ask(-1),
        Action.ask(91),
        Action.ask(True),
        Action.ask(1.0),
        Action.ask("1"),
        Action.ask(None),
        Action.ask(np.float64(2.0)),
    ],
)
def test_illegal_item_is_rejected_without_state_change(bad):
    env = make_env()
    before = env.state
    with pytest.raises(ActionError):
        env.step(bad)
    assert env.state == before
    assert env.state.mask == empty_state().mask


def test_repeated_item_is_rejected_without_state_change():
    env = make_env()
    env.step(Action.ask(7))
    before = env.state
    with pytest.raises(ActionError):
        env.step(Action.ask(7))
    assert env.state == before
    assert env.state.n_answered == 1


def test_step_after_termination_is_rejected_and_state_frozen():
    env = make_env()
    result = env.step(Action.stop_neg())
    assert result.done is True
    frozen = env.state
    for action in (Action.ask(1), Action.stop_pos(), Action.stop_neg()):
        with pytest.raises(ActionError):
            env.step(action)
        assert env.state == frozen


def test_budget_zero_blocks_ask_and_allows_stop():
    env = make_env(budget=0)
    with pytest.raises(ActionError):
        env.step(Action.ask(1))
    result = env.step(Action.stop_neg())
    assert result.done is True
    assert result.state.n_answered == 0
    assert result.prediction == 0


def test_budget_90_requires_explicit_stop_after_last_item():
    env = make_env(budget=N_ITEMS)
    for item in range(1, N_ITEMS + 1):
        env.step(Action.ask(item))
    assert env.state.n_answered == N_ITEMS
    with pytest.raises(ActionError):
        env.step(Action.ask(1))
    result = env.step(Action.stop_pos())
    assert result.done is True
    assert result.prediction == 1


def test_budget_1_blocks_second_ask():
    env = make_env(budget=1)
    env.step(Action.ask(3))
    with pytest.raises(ActionError):
        env.step(Action.ask(4))


def test_default_budget_is_40_and_masks_the_41st_ask():
    env = make_env()
    assert env.budget == 40
    for item in range(1, 41):
        env.step(Action.ask(item))
    assert env.state.n_answered == 40
    with pytest.raises(ActionError):
        env.step(Action.ask(41))
    assert env.state.n_answered == 40
    result = env.step(Action.stop_pos())
    assert result.done is True and result.prediction == 1



def test_environment_copies_input_array():
    values = np.zeros(N_ITEMS, dtype=np.int64)
    env = ReplayEnv(values, 0)
    values[0] = 4
    assert env.step(Action.ask(1)).state.values[0] == 0


def test_stop_reward_uses_class_conditional_penalty():
    x = np.zeros(N_ITEMS, dtype=np.int64)
    positive = ReplayEnv(x, 1, lambda_fn=0.9, lambda_fp=0.1, p_pos=0.4, p_neg=0.6)
    wrong_negative = positive.step(Action.stop_neg())
    assert wrong_negative.reward == pytest.approx(-0.9 / 0.4)

    positive2 = ReplayEnv(x, 1, lambda_fn=0.9, lambda_fp=0.1, p_pos=0.4, p_neg=0.6)
    assert positive2.step(Action.stop_pos()).reward == pytest.approx(0.0)

    negative = ReplayEnv(x, 0, lambda_fn=0.9, lambda_fp=0.1, p_pos=0.4, p_neg=0.6)
    assert negative.step(Action.stop_pos()).reward == pytest.approx(-0.1 / 0.6)
    negative2 = ReplayEnv(x, 0, lambda_fn=0.9, lambda_fp=0.1, p_pos=0.4, p_neg=0.6)
    assert negative2.step(Action.stop_neg()).reward == pytest.approx(0.0)


def test_zero_question_stop_is_legal_and_reports_zero_budget_used():
    env = make_env(y=1, budget=40)
    result = env.step(Action.stop_pos())
    assert result.state.n_answered == 0
    assert result.prediction == 1
    assert result.reward == pytest.approx(0.0)
