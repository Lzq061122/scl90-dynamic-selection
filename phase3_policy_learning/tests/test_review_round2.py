"""第二轮审查的三个可复现反例（REVIEW_0d91f53）。

每个用例先按审查给出的最小参数复现缺陷，再锁住修正后的语义：
1. 批量停止扫描必须与逐步 ``decide`` 共用同一语义（含 ``min_items``）。
2. 墙钟到点后不得再开启下一次矩阵预测。
3. 资源不足一个完整预算时，不得把强制分类当作完整 episode 计入指标。
"""

from __future__ import annotations

import numpy as np
import pytest

from p3 import smoke
from p3.constants import REASON_BUDGET, REASON_EARLY_POSITIVE
from p3.stop import StopPolicy, decide


def _scan(probs, labels, stop):
    return smoke._apply_stop_scan(
        np.asarray(probs, dtype=float),
        np.asarray(labels, dtype=np.int64),
        stop,
        lambda_fn=1.0,
        lambda_fp=1.0,
        p_pos=0.5,
        p_neg=0.5,
    )


def test_batch_scan_honours_min_items_like_decide():
    stop = StopPolicy(max_items=40, hi=0.8, lo=0.1, thr=0.5, min_items=1)
    probs = np.array([[0.01, 0.9]])
    labels = np.array([1])

    # 逐步语义：0 题时必须继续（min_items=1），第 1 题后 p>=hi 判阳。
    assert decide(stop, 0.01, 0).stop is False
    assert decide(stop, 0.9, 1).stop is True

    run = _scan(probs, labels, stop)

    assert int(run["asks"][0]) == 1
    assert int(run["predictions"][0]) == 1
    assert run["reasons"] == {REASON_EARLY_POSITIVE: 1}
    assert bool(run["complete"][0]) is True


def test_batch_scan_and_decide_agree_on_every_prefix():
    stop = StopPolicy(max_items=3, hi=0.7, lo=0.15, thr=0.5, min_items=0)
    rng = np.random.default_rng(11)
    probs = rng.random((40, 4))
    labels = rng.integers(0, 2, size=40).astype(np.int64)
    run = _scan(probs, labels, stop)

    for i in range(probs.shape[0]):
        expected = None
        for n in range(probs.shape[1]):
            decision = decide(stop, float(probs[i, n]), n)
            if decision.stop:
                expected = (n, int(decision.prediction), decision.reason)
                break
        assert expected is not None
        assert int(run["asks"][i]) == expected[0]
        assert int(run["predictions"][i]) == expected[1]
        assert bool(run["complete"][i]) is True


def test_truncated_prefix_is_incomplete_not_a_forced_prediction():
    # 前缀只到 n=1，而 max_items=40：策略本应继续问，资源却已耗尽。
    stop = StopPolicy(max_items=40, hi=0.9, lo=0.1, thr=0.5, min_items=0)
    probs = np.full((2, 2), 0.5)
    labels = np.array([1, 0])

    run = _scan(probs, labels, stop)

    assert list(bool(v) for v in run["complete"]) == [False, False]
    assert set(int(v) for v in run["predictions"]) == {-1}
    assert run["reasons"] == {}


def test_ledger_requires_a_whole_budget_per_episode():
    ledger = smoke.Ledger(max_episodes=100, max_asks=1, deadline=1e9, clock=lambda: 0.0)

    # 原策略预算 40 题、资源仅够 1 题：不得把预算压到 1 题后照跑。
    assert ledger.plan("fixed_asc", available_episodes=5, budget=40) is None
    assert ledger.stopped_by == "asks"
    assert ledger.skipped == ["fixed_asc"]


def test_ledger_allocates_complete_budgets_only():
    ledger = smoke.Ledger(max_episodes=100, max_asks=81, deadline=1e9, clock=lambda: 0.0)

    planned = ledger.plan("fixed_asc", available_episodes=5, budget=40)

    assert planned == (2, 40)


class _StubModel:
    def __init__(self, clock):
        self.clock = clock
        self.calls = 0

    def predict_matrix(self, rows):
        self.calls += 1
        self.clock.t += 0.1
        return np.full(len(rows), 0.5)

    def probability(self, state):  # pragma: no cover - 批量路径不使用
        return 0.5


def test_wall_clock_stops_selecting_before_next_matrix_call():
    class Clock:
        def __init__(self):
            self.t = 0.0

        def __call__(self):
            return self.t

    clock = Clock()
    ledger = smoke.Ledger(max_episodes=100, max_asks=10_000, deadline=0.05, clock=clock)
    model = _StubModel(clock)
    X_inner = np.zeros((4, 90), dtype=np.int64)
    y_inner = np.array([0, 1, 0, 1], dtype=np.int64)

    with pytest.raises(smoke.WallClockExpired):
        smoke._select_per_method(
            model,
            X_inner,
            y_inner,
            budget=4,
            choosers={"eig": lambda state, p: 1},
            lambda_fn=1.0,
            lambda_fp=1.0,
            p_pos=0.5,
            p_neg=0.5,
            min_recall=0.5,
            min_specificity=0.5,
            ledger=ledger,
        )

    assert ledger.stopped_by == "wall"
    assert model.calls <= 2


def test_sequential_loop_stops_at_wall_clock():
    class Clock:
        def __init__(self):
            self.t = 0.0

        def __call__(self):
            return self.t

    clock = Clock()
    ledger = smoke.Ledger(max_episodes=10, max_asks=10_000, deadline=0.0, clock=clock)
    model = _StubModel(clock)
    model.predict_matrix = lambda rows: np.full(len(rows), 0.5)  # 只推进时钟
    stop = StopPolicy(max_items=4, hi=0.9, lo=0.1, thr=0.5, min_items=0)

    outcome = smoke._simulate_sequential(
        model,
        None,
        np.zeros((3, 90), dtype=np.int64),
        np.array([0, 1, 0], dtype=np.int64),
        chooser=lambda state, p: 1,
        stop=stop,
        budget=4,
        ledger=ledger,
        lambda_fn=1.0,
        lambda_fp=1.0,
        p_pos=0.5,
        p_neg=0.5,
    )

    assert ledger.stopped_by == "wall"
    assert outcome["run"]["predictions"].size == 0


def _synthetic(n_rows: int = 200, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n_rows, 90))
    y = ((X[:, :6] >= 3).sum(axis=1) >= 3).astype(np.int64)
    return X, y


def _tiny_kwargs(**overrides):
    base = dict(
        seed=3,
        max_subjects=4,
        max_episodes=8,
        max_asks=400,
        wall_seconds=600.0,
        budget=4,
        model_params={"max_iter": 10},
    )
    base.update(overrides)
    return base


def test_workpoint_sets_the_registered_constraints():
    X, y = _synthetic()
    primary = smoke.run_smoke(X, y, **_tiny_kwargs())
    assert primary["config"]["workpoint"] == "primary"
    assert primary["config"]["constraints"] == {"min_recall": 0.95, "min_specificity": 0.80}

    dev = smoke.run_smoke(X, y, workpoint="dev", **_tiny_kwargs())
    assert dev["config"]["constraints"] == {"min_recall": 0.80, "min_specificity": 0.80}

    override = smoke.run_smoke(X, y, min_recall=0.5, min_specificity=0.5, **_tiny_kwargs())
    assert override["config"]["constraints"] == {
        "min_recall": 0.5,
        "min_specificity": 0.5,
    }


def test_prediction_budget_is_an_independent_cap():
    X, y = _synthetic()
    report = smoke.run_smoke(X, y, max_predictions=1, **_tiny_kwargs())

    assert report["limits"]["max_predictions"] == 1
    assert report["limits"]["stopped_by"] == "predictions"
    assert report["limits"]["complete"] is False
    assert report["limits"]["asks_used"] == 0
