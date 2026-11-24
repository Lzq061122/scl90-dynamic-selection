"""回放引擎测试：停止语义、题量计数、未答题访问限制、反事实回放。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c.config import N_ITEMS  # noqa: E402
from p3c.engine import (  # noqa: E402
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    StopRule,
    apply_stop,
    continue_from_state,
    generate_trajectories,
)


class ConstModel:
    """所有状态同一概率，便于人工验算。"""

    def __init__(self, p: float):
        self.p = p

    def predict_masked(self, Z):
        Z = np.asarray(Z, dtype=float)
        return np.full(Z.shape[0], self.p)


class SpyModel:
    """记录每次被调用的状态矩阵，用于检查未答题是否泄漏。"""

    def __init__(self):
        self.seen = []

    def predict_masked(self, Z):
        Z = np.asarray(Z, dtype=float)
        self.seen.append(Z.copy())
        return np.clip(np.nan_to_num(Z, nan=0.0).sum(axis=1) / 90.0, 0, 1)


class StubSelector:
    """按题号顺序返回“最小未答题”，便于验证继续提问的题量计数。"""

    def select(self, model, Z, asked, p_now):
        out = np.empty(Z.shape[0], dtype=np.int16)
        for i in range(Z.shape[0]):
            out[i] = int(np.argmax(~asked[i]))
        return out


def apply_stop_reference(PS, rule: StopRule):
    PS = np.asarray(PS)
    n, cols = PS.shape
    k_total = cols - 1
    limit = min(rule.max_items, k_total)
    cost = np.full(n, limit, dtype=int)
    pred = (PS[:, limit] >= rule.thr).astype(int)
    reason = np.full(n, REASON_BUDGET, dtype=int)
    for i in range(n):
        for k in range(0, limit):
            if rule.early_stop_enabled and k >= rule.min_items:
                if rule.allow_positive and PS[i, k] >= rule.hi:
                    cost[i], pred[i], reason[i] = k, 1, REASON_EARLY_POSITIVE
                    break
                if rule.allow_negative and PS[i, k] <= rule.lo:
                    cost[i], pred[i], reason[i] = k, 0, REASON_EARLY_NEGATIVE
                    break
    return cost, pred, reason


@pytest.mark.parametrize(
    "rule",
    [
        StopRule(mode="S3", max_items=5, hi=0.8, lo=0.1, thr=0.5, min_items=1),
        StopRule(mode="S3", max_items=5, hi=0.8, lo=0.1, thr=0.5, min_items=3),
        StopRule(mode="S1", max_items=4, hi=0.8, thr=0.5, min_items=0),
        StopRule(mode="S2", max_items=4, lo=0.1, thr=0.5, min_items=2),
        StopRule(mode="S0", max_items=6, thr=0.4),
        StopRule(mode="S3", max_items=10, hi=0.5, lo=0.2, thr=0.35, min_items=1),
    ],
)
def test_apply_stop_matches_reference(rule):
    rng = np.random.default_rng(0)
    PS = rng.random((50, 11))
    out = apply_stop(PS, rule, k_total=10)
    c, p, r = apply_stop_reference(PS, rule)
    assert np.array_equal(out["cost"].astype(int), c)
    assert np.array_equal(out["pred"].astype(int), p)
    assert np.array_equal(out["reason"].astype(int), r)


def test_budget_priority_over_early_stop():
    """达到预算点时不得再判为“提前”停止。"""
    PS = np.array([[0.5, 0.5, 0.95]])
    rule = StopRule(mode="S3", max_items=2, hi=0.9, lo=0.1, thr=0.5, min_items=0)
    out = apply_stop(PS, rule, k_total=2)
    assert int(out["cost"][0]) == 2
    assert int(out["reason"][0]) == REASON_BUDGET
    assert int(out["pred"][0]) == 1


def test_min_items_blocks_early_stop():
    PS = np.array([[0.5, 0.99, 0.99]])
    rule = StopRule(mode="S3", max_items=2, hi=0.9, lo=0.1, thr=0.5, min_items=2)
    out = apply_stop(PS, rule, k_total=2)
    assert int(out["cost"][0]) == 2
    assert int(out["reason"][0]) == REASON_BUDGET


def test_zero_items_never_asked_when_rule_disallows():
    """min_items>=1 时不允许 0 题就停止（0 题判定在本轮全部实验中被禁止）。"""
    PS = np.array([[0.99, 0.99, 0.99]])
    rule = StopRule(mode="S3", max_items=2, hi=0.9, lo=0.1, thr=0.5, min_items=1)
    out = apply_stop(PS, rule, k_total=2)
    assert int(out["cost"][0]) >= 1


def test_generate_trajectories_does_not_leak_unasked_items():
    """状态矩阵在任何一步都只能包含该步已问过的题。"""
    X = np.random.default_rng(1).integers(0, 5, size=(7, N_ITEMS)).astype(np.int8)
    model = SpyModel()
    plan = np.tile(np.arange(N_ITEMS, dtype=np.int16), (7, 1))[:, :6]
    out = generate_trajectories(model, X, "fixed", 6, plan=plan)
    assert len(model.seen) == 7
    for step, Z in enumerate(model.seen):
        asked = ~np.isnan(Z)
        assert asked.sum(axis=1).tolist() == [step] * 7
        for i in range(7):
            assert np.array_equal(np.where(asked[i])[0], out["items"][i, :step])
    assert out["PS"].shape == (7, 7)


def test_generate_trajectories_rejects_repeated_item():
    X = np.zeros((2, N_ITEMS), dtype=np.int8)
    plan = np.array([[0, 0, 1], [0, 0, 1]], dtype=np.int16)
    with pytest.raises(RuntimeError):
        generate_trajectories(ConstModel(0.5), X, "fixed", 3, plan=plan)


class TriggerModel:
    """当某个触发题被回答到 ≥3 分时，概率跳到 0.95。"""

    def __init__(self, trigger: int, base: float = 0.1):
        self.trigger = trigger
        self.base = base

    def predict_masked(self, Z):
        Z = np.asarray(Z, dtype=float)
        n = Z.shape[0]
        p = np.full(n, self.base)
        hit = np.nan_to_num(Z[:, self.trigger], nan=0.0) >= 3
        p[hit] = 0.95
        return p


def test_continue_from_state_counts_extra_items():
    trigger = 4
    X = np.zeros((1, N_ITEMS), dtype=np.int8)
    X[0, trigger] = 4
    model = TriggerModel(trigger)
    items = np.tile(np.arange(N_ITEMS, dtype=np.int16), (1, 1))  # 假设前 10 题已按序问过
    cost = np.array([2])
    out = continue_from_state(
        model, X, np.array([0]), items, cost, StubSelector(), kmax=10, hi=0.9, thr=0.5
    )
    assert bool(out["flipped"][0])
    # 已问过 0,1；继续问 2,3,4 -> 问到触发题需要 3 题
    assert int(out["extra_items"][0]) == 3
    assert int(out["first_pos_at"][0]) == 5


def test_continue_from_state_without_flip_reports_nan():
    X = np.zeros((1, N_ITEMS), dtype=np.int8)
    model = TriggerModel(89)  # 触发题为最后一道，且该题答案为 0，永远不会触发
    items = np.tile(np.arange(N_ITEMS, dtype=np.int16), (1, 1))
    out = continue_from_state(
        model, X, np.array([0]), items, np.array([1]), StubSelector(), kmax=5, hi=0.9, thr=0.5
    )
    assert not bool(out["flipped"][0])
    assert np.isnan(out["extra_items"][0])
