"""共同停止器测试：预算优先、等号归属、0 题停止、与 p21 逐点对拍（机制 7）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.constants import (
    REASON_ASK,
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
)
from p3.stop import StopPolicy, decide

from p21.stop_semantics import StopRule, apply_stop


def test_budget_takes_priority_over_early_thresholds():
    rule = StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30)
    decision = decide(rule, 0.99, 40)
    assert decision.stop is True
    assert decision.prediction == 1
    assert decision.reason == REASON_BUDGET


def test_budget_classification_uses_threshold_at_equality():
    rule = StopPolicy(max_items=10, hi=0.75, lo=0.05, thr=0.30)
    assert decide(rule, 0.30, 10).prediction == 1
    assert decide(rule, 0.29999, 10).prediction == 0


def test_equality_enters_the_matching_early_branch():
    rule = StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30)
    pos = decide(rule, 0.75, 5)
    assert (pos.stop, pos.prediction, pos.reason) == (True, 1, REASON_EARLY_POSITIVE)
    neg = decide(rule, 0.05, 5)
    assert (neg.stop, neg.prediction, neg.reason) == (True, 0, REASON_EARLY_NEGATIVE)


def test_between_thresholds_continues_asking():
    rule = StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30)
    decision = decide(rule, 0.30, 5)
    assert decision.stop is False
    assert decision.prediction is None
    assert decision.reason == REASON_ASK


def test_zero_items_stop_is_allowed_when_min_items_is_zero():
    rule = StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30)
    decision = decide(rule, 0.95, 0)
    assert decision.stop is True
    assert decision.reason == REASON_EARLY_POSITIVE


def test_min_items_defers_early_stopping():
    rule = StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30, min_items=3)
    assert decide(rule, 0.99, 2).stop is False
    assert decide(rule, 0.99, 3).stop is True


def test_policy_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        StopPolicy(max_items=-1, hi=0.75, lo=0.05, thr=0.30)
    with pytest.raises(ValueError):
        StopPolicy(max_items=40, hi=0.05, lo=0.75, thr=0.30)
    with pytest.raises(ValueError):
        StopPolicy(max_items=40, hi=1.5, lo=0.05, thr=0.30)


def test_matches_p21_semantics_over_full_grid():
    ps = np.round(np.linspace(0.0, 1.0, 201), 6)
    for hi, lo, thr in ((0.95, 0.02, 0.70), (0.75, 0.05, 0.40), (0.65, 0.10, 0.30), (0.85, 0.08, 0.50)):
        ours = StopPolicy(max_items=40, hi=hi, lo=lo, thr=thr)
        ref = StopRule(mode="S3", max_items=40, hi=hi, lo=lo, thr=thr, min_items=0)
        for n in (0, 1, 5, 20, 39, 40):
            for p in ps:
                action, prediction, reason = ref.decide(float(p), n)
                decision = decide(ours, float(p), n)
                assert decision.stop is (action == "STOP")
                assert decision.prediction == prediction
                assert decision.reason == reason


def test_matches_p21_batch_application():
    rng = np.random.default_rng(7)
    PS = rng.random((50, 41))
    rule = StopPolicy(max_items=40, hi=0.75, lo=0.05, thr=0.30)
    ref_rule = StopRule(mode="S3", max_items=40, hi=0.75, lo=0.05, thr=0.30, min_items=0)
    cost, pred, reason = apply_stop(PS, ref_rule)

    our_cost = np.empty(50, dtype=int)
    our_pred = np.empty(50, dtype=int)
    our_reason = np.empty(50, dtype=int)
    for row in range(50):
        for n in range(41):
            decision = decide(rule, float(PS[row, n]), n)
            if decision.stop:
                our_cost[row] = n
                our_pred[row] = decision.prediction
                our_reason[row] = decision.reason
                break
        else:  # pragma: no cover - 预算点必然停止
            raise AssertionError("stop policy never stopped at budget")
    np.testing.assert_array_equal(our_cost, cost)
    np.testing.assert_array_equal(our_pred, pred)
    np.testing.assert_array_equal(our_reason, reason)
