"""第三轮审查的三个可复现反例（REVIEW_1395cd1）。

每个用例先按审查给出的最小参数复现缺陷，再锁住修正后的语义：
1. 预计算额度必须在构造/预测之前检查；超限时不执行任何矩阵调用。
2. 自适应题序的墙钟检查必须进入逐受测者、逐题循环。
3. 中断轨迹必须作为 partial 单列，而不是被丢弃后报 0。
"""

from __future__ import annotations

import numpy as np
import pytest

from p3 import smoke
from p3.stop import StopPolicy


class Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


class CountingModel:
    """记录矩阵调用次数；可选地在每次单条预测时推进时钟。"""

    def __init__(self, clock: Clock | None = None, advance: float = 0.0, free_calls: int = 0) -> None:
        self.clock = clock
        self.advance = advance
        self.free_calls = free_calls
        self.matrix_calls = 0
        self.probability_calls = 0

    def predict_matrix(self, rows):
        self.matrix_calls += 1
        return np.full(len(rows), 0.5)

    def probability(self, state):
        self.probability_calls += 1
        if self.clock is not None and self.probability_calls > self.free_calls:
            self.clock.t += self.advance
        return 0.5


def test_prediction_cap_is_checked_before_any_matrix_call():
    ledger = smoke.Ledger(
        max_episodes=100,
        max_asks=10_000,
        deadline=1e9,
        clock=lambda: 0.0,
        max_predictions=1,
    )
    model = CountingModel()
    X_inner = np.zeros((4, 90), dtype=np.int64)
    y_inner = np.array([0, 1, 0, 1], dtype=np.int64)

    # 4 行 × 预算 4 = 16 次揭示，已超过上限 1：必须在预测前就拒绝。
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

    assert model.matrix_calls == 0
    assert ledger.predicted_reveals == 0
    assert ledger.stopped_by == "predictions"


@pytest.mark.parametrize("cap,accepted,extra_ok", [(16, True, False), (15, False, None), (17, True, True)])
def test_prediction_reserve_honours_the_cap_boundary(cap, accepted, extra_ok):
    ledger = smoke.Ledger(
        max_episodes=10,
        max_asks=1_000,
        deadline=1e9,
        clock=lambda: 0.0,
        max_predictions=cap,
    )

    assert ledger.reserve_predictions(16) is accepted
    assert ledger.predicted_reveals == (16 if accepted else 0)
    if accepted:
        assert ledger.reserve_predictions(1) is extra_ok
        assert ledger.predicted_reveals == (17 if extra_ok else 16)
        if not extra_ok:
            assert ledger.stopped_by == "predictions"


def test_adaptive_order_generation_stops_at_the_wall_clock():
    clock = Clock(0.0)
    model = CountingModel(clock, advance=0.1)
    ledger = smoke.Ledger(max_episodes=100, max_asks=10_000, deadline=0.05, clock=clock)
    calls = {"n": 0}

    def chooser(state, p):
        calls["n"] += 1
        return 1

    with pytest.raises(smoke.WallClockExpired):
        smoke._adaptive_probability_matrix(
            model,
            np.zeros((3, 90), dtype=np.int64),
            chooser=chooser,
            budget=4,
            guard=ledger.check_wall,
        )

    # 第一次单条预测就把时钟推过截止点：不得再发起第二次选题。
    assert calls["n"] == 0
    assert ledger.stopped_by == "wall"


def _sequential(model, X_block, y_block, *, budget, ledger, chooser=None):
    if chooser is None:
        chooser = lambda state, p: state.n_answered + 1
    return smoke._simulate_sequential(
        model,
        None,
        X_block,
        y_block,
        chooser=chooser,
        stop=StopPolicy(max_items=budget, hi=0.99, lo=0.01, thr=0.5, min_items=0),
        budget=budget,
        ledger=ledger,
        lambda_fn=1.0,
        lambda_fp=1.0,
        p_pos=0.5,
        p_neg=0.5,
    )


def test_interrupted_trajectory_after_first_item_is_reported_as_partial():
    clock = Clock(0.0)
    ledger = smoke.Ledger(max_episodes=10, max_asks=10_000, deadline=0.1, clock=clock)
    # 第一次单条预测不推进时钟：第 1 题得以揭示；第 2 题预测后越过截止点。
    model = CountingModel(clock, advance=0.1, free_calls=1)

    outcome = _sequential(
        model, np.zeros((3, 90), dtype=np.int64), np.array([1, 0, 1], dtype=np.int64),
        budget=4, ledger=ledger,
    )
    summary = smoke._summarise("eig", outcome["run"], np.array([1, 0, 1], dtype=np.int64))

    assert outcome["truncated"] is True
    assert summary["n_episodes"] == 0
    assert summary["partial_episodes"] == 1
    assert summary["partial_asks"] == 1
    assert summary["mean_asks"] is None
    assert summary["recall"] is None


def test_interrupted_trajectory_before_last_item_is_reported_as_partial():
    clock = Clock(0.0)
    ledger = smoke.Ledger(max_episodes=10, max_asks=10_000, deadline=0.25, clock=clock)
    model = CountingModel(clock, advance=0.1)

    # 预算 3 题：第 1、2 题揭示后，第 3 题的预测把时钟推过截止点。
    outcome = _sequential(
        model, np.zeros((2, 90), dtype=np.int64), np.array([1, 0], dtype=np.int64),
        budget=3, ledger=ledger,
    )
    summary = smoke._summarise("eig", outcome["run"], np.array([1, 0], dtype=np.int64))

    assert ledger.asks == 2
    assert summary["partial_episodes"] == 1
    assert summary["partial_asks"] == 2


def test_expired_clock_skips_fitting_and_reports_abort():
    class ExpiringClock:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self) -> float:
            self.calls += 1
            return 0.0 if self.calls == 1 else 100.0

    rng = np.random.default_rng(5)
    X = rng.integers(0, 5, size=(120, 90))
    y = ((X[:, :6] >= 3).sum(axis=1) >= 3).astype(np.int64)

    report = smoke.run_smoke(
        X,
        y,
        seed=3,
        max_subjects=4,
        max_episodes=8,
        max_asks=400,
        wall_seconds=1.0,
        budget=4,
        model_params={"max_iter": 10},
        clock=ExpiringClock(),
    )

    # 拟合前就已过期：不新开拟合、不选参、不回放。
    assert report["limits"]["stopped_by"] == "wall"
    assert report["limits"]["complete"] is False
    assert report["results"] == []
    assert report["config"]["model_params_hash"] is None
    assert report["diagnostics"]["empty_state_probability"] is None
    assert report["limits"]["predicted_reveals"] == 0


def test_ask_exhaustion_on_the_last_prediction_is_reported_as_partial():
    ledger = smoke.Ledger(max_episodes=10, max_asks=1, deadline=1e9, clock=lambda: 0.0)
    model = CountingModel()

    outcome = _sequential(
        model, np.zeros((2, 90), dtype=np.int64), np.array([1, 0], dtype=np.int64),
        budget=3, ledger=ledger,
    )
    summary = smoke._summarise("eig", outcome["run"], np.array([1, 0], dtype=np.int64))

    assert ledger.asks == 1
    assert summary["partial_episodes"] == 1
    assert summary["partial_asks"] == 1
    assert summary["total_asks"] == 0
