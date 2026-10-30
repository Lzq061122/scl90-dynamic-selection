"""episode 驱动：停止器与策略分工、预算边界、轨迹记录（机制 7 的组合面）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.constants import N_ITEMS, REASON_BUDGET, REASON_EARLY_POSITIVE
from p3.env import ReplayEnv
from p3.model_api import EmpiricalModel
from p3.policies import FixedOrderPolicy
from p3.runner import run_episode
from p3.stop import StopPolicy


class StubModel:
    """固定概率的假预测器，用于把停止器行为与真实模型隔离。"""

    def __init__(self, p: float) -> None:
        self.p = p
        self.calls = 0

    def probability(self, state) -> float:
        self.calls += 1
        return self.p

    def probabilities_batch(self, states):
        return np.full(len(states), self.p)


def make_env(values, y=0, **kwargs):
    return ReplayEnv(np.array(values, dtype=np.int64), y, **kwargs)


def test_zero_item_episode_answers_nothing():
    env = make_env([0] * N_ITEMS)
    trace = run_episode(
        env,
        FixedOrderPolicy(list(range(1, N_ITEMS + 1))),
        StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30),
        StubModel(0.99),
    )
    assert trace.n_answered == 0
    assert trace.prediction == 1
    assert trace.reason == REASON_EARLY_POSITIVE
    assert list(trace.items) == []


def test_fixed_order_follows_the_sequence():
    env = make_env([1] * N_ITEMS)
    trace = run_episode(
        env,
        FixedOrderPolicy([5, 3, 9, 1]),
        StopPolicy(max_items=3, hi=0.99, lo=0.0, thr=0.5),
        StubModel(0.5),
    )
    assert list(trace.items) == [5, 3, 9]
    assert trace.reason == REASON_BUDGET
    assert trace.n_answered == 3


def test_budget_stop_classifies_with_threshold():
    env = make_env([1] * N_ITEMS)
    trace = run_episode(
        env,
        FixedOrderPolicy(list(range(1, N_ITEMS + 1))),
        StopPolicy(max_items=2, hi=0.99, lo=0.0, thr=0.40),
        StubModel(0.40),
    )
    assert trace.n_answered == 2
    assert trace.prediction == 1
    assert trace.reason == REASON_BUDGET


def test_reward_accumulates_ask_cost_and_terminal_penalty():
    env = make_env([1] * N_ITEMS, y=1, lambda_fn=0.8, lambda_fp=0.2, p_pos=0.5, p_neg=0.5)
    trace = run_episode(
        env,
        FixedOrderPolicy(list(range(1, N_ITEMS + 1))),
        StopPolicy(max_items=3, hi=0.99, lo=0.0, thr=0.5),
        StubModel(0.1),
    )
    assert trace.n_answered == 3
    assert list(trace.rewards) == [-1.0, -1.0, -1.0, pytest.approx(-0.8 / 0.5)]
    assert trace.total_reward == pytest.approx(-3.0 - 0.8 / 0.5)


def test_trace_lengths_stay_consistent():
    env = make_env([2] * N_ITEMS)
    trace = run_episode(
        env,
        FixedOrderPolicy(list(range(1, N_ITEMS + 1))),
        StopPolicy(max_items=5, hi=0.99, lo=0.0, thr=0.5),
        StubModel(0.5),
    )
    assert len(trace.items) == len(trace.values) == len(trace.rewards) - 1
    assert len(trace.rewards) == trace.n_answered + 1
    assert trace.done is True


def test_immediate_baseline_never_asks():
    env = make_env([4] * N_ITEMS, y=1)
    trace = run_episode(
        env,
        FixedOrderPolicy(list(range(1, N_ITEMS + 1))),
        StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30),
        StubModel(0.5),
        immediate_prediction=1,
    )
    assert list(trace.items) == []
    assert trace.prediction == 1
    assert trace.n_answered == 0


def test_empirical_model_uses_exact_match_then_prior():
    X = np.array(
        [
            [1, 0, 0] + [0] * (N_ITEMS - 3),
            [1, 1, 0] + [0] * (N_ITEMS - 3),
        ],
        dtype=np.int64,
    )
    y = np.array([1, 0], dtype=np.int64)
    model = EmpiricalModel.from_arrays(X, y)
    assert model.prior == pytest.approx(0.5)
    assert model.probability(model.empty()) == pytest.approx(0.5)
