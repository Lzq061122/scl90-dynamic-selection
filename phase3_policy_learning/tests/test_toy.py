"""Synthetic long-horizon value tasks: hand-checkable optima and a tabular learner."""

from __future__ import annotations

import pytest

from p3 import toy


def test_task_joint_normalises() -> None:
    for task in (toy.TASK_XOR_SPEC, toy.TASK_CONTROL_SPEC):
        total = sum(task.joint.values())
        assert total == pytest.approx(1.0, abs=1e-12)
        assert len(task.joint) == 8


def test_xor_label_is_the_parity_of_the_two_informative_items() -> None:
    for (a, b, _z), weight in toy.TASK_XOR_SPEC.joint.items():
        assert weight > 0.0
        assert toy.TASK_XOR_SPEC.label({1: a, 2: b, 3: _z}) == (a ^ b)
    for (a, _b, _z) in toy.TASK_CONTROL_SPEC.joint:
        assert toy.TASK_CONTROL_SPEC.label({1: a, 2: _b, 3: _z}) == a


def test_exact_optimum_matches_the_hand_value() -> None:
    # Two asks (A, B) determine the parity: -0.02 with no error.
    assert toy.exact_value(toy.TASK_XOR) == pytest.approx(-0.02, abs=1e-12)
    # One ask (A) determines y: -0.01 with no error.
    assert toy.exact_value(toy.TASK_CONTROL) == pytest.approx(-0.01, abs=1e-12)


def test_one_step_greedy_is_myopic_on_xor_but_optimal_on_control() -> None:
    # Ask Z alone: -0.01 for the ask and -0.20 for the 20% error.
    assert toy.one_step_value(toy.TASK_XOR) == pytest.approx(-0.21, abs=1e-12)
    assert toy.one_step_value(toy.TASK_CONTROL) == pytest.approx(-0.01, abs=1e-12)


def test_the_gap_is_where_long_horizon_value_lives() -> None:
    xor_gap = toy.exact_value(toy.TASK_XOR) - toy.one_step_value(toy.TASK_XOR)
    control_gap = toy.exact_value(toy.TASK_CONTROL) - toy.one_step_value(toy.TASK_CONTROL)
    assert xor_gap == pytest.approx(0.19, abs=1e-12)
    assert control_gap == pytest.approx(0.0, abs=1e-12)


def test_exact_value_never_below_the_always_answer_baseline() -> None:
    for task in (toy.TASK_XOR_SPEC, toy.TASK_CONTROL_SPEC):
        assert toy.exact_value(task) >= toy.answer_all_value(task) - 1e-12


def test_env_reward_and_terminal_rules_match_the_exact_rule() -> None:
    env = toy.ToyEnv(toy.TASK_XOR, answers=(1, 0, 1))
    state = env.reset()
    assert state.n_answered == 0
    state, reward, done, info = env.step(state, toy.ASK_ITEM, item=1)
    assert reward == pytest.approx(-toy.ASK_COST)
    assert state.is_answered(1) and state.values[0] == 1
    assert not done and info["prediction"] is None
    with pytest.raises(toy.ToyActionError):
        env.step(state, toy.ASK_ITEM, item=1)
    stopped, reward2, done2, info2 = env.step(state, toy.STOP_POS)
    assert done2 and reward2 == pytest.approx(0.0)
    assert info2["prediction"] == 1

    wrong = toy.ToyEnv(toy.TASK_XOR, answers=(0, 0, 0))
    _, reward3, done3, info3 = wrong.step(wrong.reset(), toy.STOP_POS)
    assert done3 and reward3 == pytest.approx(-toy.WRONG_COST)
    assert info3["prediction"] == 1


def test_item_limit_masks_every_ask() -> None:
    env = toy.ToyEnv(toy.TASK_CONTROL, answers=(1, 0, 1))
    state = env.reset()
    for item in (1, 2, 3):
        state, _, done, _ = env.step(state, toy.ASK_ITEM, item=item)
        assert not done
    with pytest.raises(toy.ToyActionError):
        env.step(state, toy.ASK_ITEM, item=1)
    assert toy.legal_ids(state) == (toy.ID_STOP_POS, toy.ID_STOP_NEG)


def test_preset_permutations_are_distinct_and_never_the_identity() -> None:
    orders = [toy.permutation_for_seed(seed) for seed in toy.PRESET_SEEDS]
    assert len(set(orders)) == len(orders)
    assert all(order != (1, 2, 3) for order in orders)
    for order in orders:
        assert sorted(order) == [1, 2, 3]


def test_permutation_preserves_the_joint_distribution() -> None:
    order = (3, 1, 2)
    permuted = toy.permute_task(toy.TASK_XOR, order)
    assert sum(permuted.joint.values()) == pytest.approx(1.0, abs=1e-12)
    assert toy.exact_value(permuted) == pytest.approx(toy.exact_value(toy.TASK_XOR), abs=1e-12)
    assert toy.one_step_value(permuted) == pytest.approx(
        toy.one_step_value(toy.TASK_XOR), abs=1e-12
    )


def test_learner_reaches_the_exact_optimum_on_both_tasks() -> None:
    report = toy.run_batch(
        seeds=(0, 1, 2),
        episodes_per_task=4000,
        task_names=(toy.TASK_XOR, toy.TASK_CONTROL),
        wall_seconds=120.0,
    )
    assert report["completed"] is True
    for cell in report["cells"]:
        assert cell["error_rate"] == pytest.approx(0.0, abs=1e-12)
        assert cell["regret"] <= 0.005 + 1e-12
