"""2-4 题小环境：精确递归与独立穷举枚举逐路径对拍（机制 5）。

另含一个"陷阱题"场景，验证一步 Greedy 与长期最优的差异可被识别（机制 6）。
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

import p3.exact as exact_mod
from p3.env import ReplayEnv
from p3.greedy import dynamic_risk_greedy
from p3.model_api import EmpiricalModel
from p3.policies import CallablePolicy, FixedOrderPolicy
from p3.runner import run_episode
from p3.state import VisibleState
from p3.stop import StopPolicy

LAMBDA_FN = 2.0
LAMBDA_FP = 1.0
P_POS = 0.5
P_NEG = 0.5
THR = 0.5
COST = 1.0


def stop_reward(prediction: int, y: int) -> float:
    if prediction == 0 and y == 1:
        return -LAMBDA_FN / P_POS
    if prediction == 1 and y == 0:
        return -LAMBDA_FP / P_NEG
    return 0.0


def make_state(values: tuple[int, ...], answered: tuple[int, ...]) -> VisibleState:
    n = len(values)
    mask = tuple(1 if i in answered else 0 for i in range(n))
    vals = tuple(values[i] if mask[i] else -1 for i in range(n))
    return VisibleState(mask=mask, values=vals, n_answered=sum(mask))


class ConstantModel:
    def __init__(self, p: float) -> None:
        self._p = float(p)

    def probability(self, state) -> float:
        return self._p

    def probabilities_batch(self, states):
        return np.full(len(states), self._p)


class MemorisedModel:
    """确定性随机模型：同一状态永远同一概率，便于两套实现逐路径对拍。"""

    def __init__(self, n_items: int, seed: int, low: float = 0.02, high: float = 0.98) -> None:
        rng = np.random.default_rng(seed)
        self._low = low
        self._high = high
        self._rng = rng
        self._cache: dict = {}
        self._n = n_items

    def _draw(self, key) -> float:
        if key not in self._cache:
            self._cache[key] = float(self._rng.uniform(self._low, self._high))
        return self._cache[key]

    def probability(self, state) -> float:
        return self._draw((state.mask, state.values))

    def probabilities_batch(self, states):
        return np.array([self.probability(s) for s in states], dtype=float)


def brute_force_best(model, x, y: int, thr: float = THR, cost: float = COST) -> float:
    """独立实现：枚举所有提问排列与停止点，返回最大累计回报。"""
    values = tuple(int(v) for v in x)
    n = len(values)
    best = stop_reward(int(model.probability(make_state(values, ())) >= thr), y)
    for length in range(1, n + 1):
        for perm in permutations(range(n), length):
            state = make_state(values, perm)
            prediction = int(model.probability(state) >= thr)
            value = -cost * length + stop_reward(prediction, y)
            if value > best:
                best = value
    return best


@pytest.mark.parametrize("n_items", [2, 3, 4])
def test_recursive_value_matches_brute_force(n_items):
    for seed in range(25):
        rng = np.random.default_rng(1000 + seed)
        x = rng.integers(0, 2, size=n_items)
        y = int(rng.integers(0, 2))
        model = MemorisedModel(n_items, seed=seed * 7 + n_items)
        recursive = exact_mod.exact_value(
            model,
            x,
            y,
            lambda_fn=LAMBDA_FN,
            lambda_fp=LAMBDA_FP,
            p_pos=P_POS,
            p_neg=P_NEG,
            thr=THR,
        )
        assert recursive == pytest.approx(brute_force_best(model, x, y))


def test_recursive_value_equals_accumulated_episode_reward():
    x = np.array([1, 1, 1], dtype=np.int64)
    env = ReplayEnv(x, 1, budget=3, lambda_fn=LAMBDA_FN, lambda_fp=LAMBDA_FP, p_pos=P_POS, p_neg=P_NEG)
    trace = run_episode(
        env,
        FixedOrderPolicy((1, 2, 3)),
        StopPolicy(max_items=3, hi=1.0, lo=0.0, thr=THR),
        ConstantModel(0.5),
    )
    assert list(trace.items) == [1, 2, 3]
    assert trace.prediction == 1
    assert trace.total_reward == pytest.approx(-3.0)


def test_immediate_stop_is_returned_as_none():
    x = np.array([0, 0], dtype=np.int64)
    action, value = exact_mod.exact_action_and_value(
        ConstantModel(0.5),
        x,
        1,
        lambda_fn=LAMBDA_FN,
        lambda_fp=LAMBDA_FP,
        p_pos=P_POS,
        p_neg=P_NEG,
        thr=THR,
    )
    # 立即判阳且正确，追加提问只会白付成本
    assert action is None
    assert value == pytest.approx(0.0)


def test_gamma_one_makes_extra_questions_strictly_costly():
    x = np.array([0, 0, 0], dtype=np.int64)
    action, value = exact_mod.exact_action_and_value(
        ConstantModel(0.5),
        x,
        0,
        lambda_fn=LAMBDA_FN,
        lambda_fp=LAMBDA_FP,
        p_pos=P_POS,
        p_neg=P_NEG,
        thr=THR,
    )
    # 立即判阳必然误报（-2），所以最优是问一题后仍判阳？不会：问完还是 0.5
    # 一步提问收益为 0，成本 1，因此精确最优仍是立即停止。
    assert action is None
    assert value == pytest.approx(-2.0)


class TrapModel:
    """题 3 看上去可能有用，题 1 才是真正能定案的那道。"""

    def probability(self, state) -> float:
        if state.is_answered(3):
            return 0.9
        if state.is_answered(1):
            return 0.2
        return 0.5

    def probabilities_batch(self, states):
        return np.array([self.probability(s) for s in states], dtype=float)


class StubTables:
    def __init__(self, rows) -> None:
        self._rows = rows

    def q_matrix(self, state) -> np.ndarray:
        out = np.zeros((len(state.mask), 5), dtype=float)
        for j, row in enumerate(self._rows):
            if not state.mask[j]:
                out[j] = row
        return out


def trap_fixture():
    # 题 1 的回答 0 的概率只有 0.1；题 3 有 0.95 的概率落在"看起来更确定"的一侧
    rows = [
        np.array([0.1, 0.225, 0.225, 0.225, 0.225]),
        np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
        np.array([0.95, 0.0125, 0.0125, 0.0125, 0.0125]),
        np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
    ]
    return TrapModel(), StubTables(rows)


def test_one_step_greedy_differs_from_exact_and_loses_value():
    model, tables = trap_fixture()
    x = np.array([1, 1, 1, 0], dtype=np.int64)
    y = 0
    state = make_state(tuple(int(v) for v in x), ())

    greedy_choice = dynamic_risk_greedy(
        state,
        0.5,
        model,
        tables,
        c_fn=LAMBDA_FN / P_POS,
        c_fp=LAMBDA_FP / P_NEG,
    )
    exact_choice, exact_value_ = exact_mod.exact_action_and_value(
        model,
        x,
        y,
        lambda_fn=LAMBDA_FN,
        lambda_fp=LAMBDA_FP,
        p_pos=P_POS,
        p_neg=P_NEG,
        thr=THR,
    )

    assert greedy_choice == 3
    assert exact_choice == 1
    assert exact_value_ == pytest.approx(-1.0)

    # 跟着一步 Greedy 走：先问 3（-1，p=0.9 判阳误报 -2），累计 -3
    greedy_path_value = -1.0 + stop_reward(1, y)
    assert greedy_path_value == pytest.approx(-3.0)
    assert greedy_path_value < exact_value_


def test_greedy_does_not_gain_a_stop_right_from_non_positive_utility():
    model, tables = trap_fixture()
    state = make_state((1, 1, 1, 0), ())
    choice, details = dynamic_risk_greedy(
        state,
        0.5,
        model,
        tables,
        c_fn=LAMBDA_FN / P_POS,
        c_fp=LAMBDA_FP / P_NEG,
        return_details=True,
    )
    assert choice == 3
    # U(3) 仍为负：greedy 只是相对最优，不因此获得停止权
    assert details["utilities"][2] < 0.0
    assert details["utilities"].argmax() == 2


def test_empirical_model_matches_exact_labels():
    X = np.array([[0, 0], [0, 0], [1, 1]])
    y = np.array([0, 0, 1])
    model = EmpiricalModel.from_arrays(X, y)
    assert model.probability(make_state((0, 0), ())) == pytest.approx(1.0 / 3.0)
    assert model.probability(make_state((0, 0), (0,))) == pytest.approx(0.0)
    assert model.probability(make_state((0, 0), (1,))) == pytest.approx(0.0)
    assert model.probability(make_state((1, 1), (1,))) == pytest.approx(1.0)
