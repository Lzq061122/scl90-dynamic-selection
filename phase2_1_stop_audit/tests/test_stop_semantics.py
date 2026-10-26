"""停止语义契约测试：预算优先、动作语义开关、离线与逐步判定一致。"""

from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from p21.stop_semantics import (
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    StopRule,
    apply_stop,
    apply_stop_legacy,
    legacy_decide,
)


def _ps(rows):
    return np.asarray(rows, dtype=float)


def _stepwise(PS, rule):
    """逐样本按 decide 走一遍，作为 apply_stop 的独立参照实现。"""
    costs, preds, reasons = [], [], []
    k_total = PS.shape[1] - 1
    for i in range(len(PS)):
        n = 0
        while True:
            action, p, why = rule.decide(PS[i, n], n)
            if action == "STOP":
                break
            n += 1
            assert n <= k_total, "stepwise reference walked past the trajectory"
        costs.append(n)
        preds.append(p)
        reasons.append(why)
    return costs, preds, reasons


def test_early_stop_label_is_not_re_decided_by_thr():
    """Phase 2 用统一 thr 重新判定早停点的标签，会被 thr 覆盖；Phase 2.1 不覆盖。"""
    rule = StopRule("S3", max_items=4, hi=0.60, lo=0.20, thr=0.70)
    PS = _ps([[0.50, 0.65, 0.65, 0.65, 0.65]])
    cost, pred, reason = apply_stop(PS, rule)
    assert cost.tolist() == [1]
    assert pred.tolist() == [1]
    assert reason.tolist() == [REASON_EARLY_POSITIVE]
    # Phase 2 在同一个早停点会用 0.65 >= 0.70 判成阴性（标签与停止原因矛盾）
    legacy_cost, legacy_pred = apply_stop_legacy(
        PS, hi=0.60, lo=0.20, thr=0.70, max_items=4
    )
    assert legacy_cost.tolist() == [1]
    assert legacy_pred.tolist() == [0]


def test_budget_takes_precedence_over_early_stop():
    """达到预算点时按 thr 分类，不再走早停判定。"""
    rule = StopRule("S3", max_items=3, hi=0.60, lo=0.20, thr=0.70)
    PS = _ps([[0.50, 0.50, 0.50, 0.65]])
    cost, pred, reason = apply_stop(PS, rule)
    assert cost.tolist() == [3]
    assert pred.tolist() == [0]
    assert reason.tolist() == [REASON_BUDGET]
    assert rule.decide(0.65, 3) == ("STOP", 0, REASON_BUDGET)
    assert rule.decide(0.50, 2) == ("ASK", None, 0)

    # Phase 2 的运行时判定在预算点仍先走早停分支，与它自己的离线实现相反：
    # 同一状态、同一规则下，离线 apply_stop 判阴，逐步回放判阳。
    legacy_rule = SimpleNamespace(mode="dynamic", max_items=3, hi=0.60, lo=0.20, thr=0.70, min_items=0)
    assert legacy_decide(0.65, 3, legacy_rule) == ("STOP", 1)
    legacy_cost, legacy_pred = apply_stop_legacy(
        PS, hi=0.60, lo=0.20, thr=0.70, max_items=3
    )
    assert legacy_cost.tolist() == [3]
    assert legacy_pred.tolist() == [0]


def test_early_stop_uses_triggering_branch_not_thr():
    """提前判阳/判阴由触发分支定标签，与 thr 无关（thr 可落在区间外）。"""
    rule = StopRule("S3", max_items=10, hi=0.90, lo=0.10, thr=0.45)
    PS = _ps([[0.50, 0.95, 1.0, 1.0], [0.50, 0.50, 0.05, 0.05], [0.50, 0.50, 0.50, 0.50]])
    cost, pred, reason = apply_stop(PS, rule)
    assert cost.tolist() == [1, 2, 3]
    assert pred.tolist() == [1, 0, 1]
    assert reason.tolist() == [
        REASON_EARLY_POSITIVE,
        REASON_EARLY_NEGATIVE,
        REASON_BUDGET,
    ]


def test_s1_never_stops_negative():
    rule = StopRule("S1", max_items=5, hi=0.80, lo=0.99, thr=0.50)
    PS = _ps([[0.01, 0.01, 0.01, 0.01, 0.01, 0.01]])
    cost, pred, _ = apply_stop(PS, rule)
    assert cost.tolist() == [5]
    assert pred.tolist() == [0]
    # 即使把 lo 调到荒谬的高位，S1 也不会提前判阴
    rule_extreme = StopRule("S1", max_items=5, hi=0.80, lo=1.5, thr=0.50)
    cost2, pred2, _ = apply_stop(PS, rule_extreme)
    assert cost2.tolist() == [5]
    assert pred2.tolist() == [0]


def test_s2_never_stops_positive():
    rule = StopRule("S2", max_items=5, hi=0.01, lo=0.20, thr=0.50)
    PS = _ps([[0.50, 0.90, 0.90, 0.10, 0.10, 0.90]])
    cost, pred, _ = apply_stop(PS, rule)
    assert cost.tolist() == [3]
    assert pred.tolist() == [0]


def test_s0_never_early_stops():
    rule = StopRule("S0", max_items=4, hi=0.01, lo=0.99, thr=0.50)
    PS = _ps([[0.50, 0.99, 0.99, 0.99, 0.99]])
    cost, pred, reason = apply_stop(PS, rule)
    assert cost.tolist() == [4]
    assert pred.tolist() == [1]
    assert reason.tolist() == [REASON_BUDGET]


def test_min_items_blocks_early_stop_but_not_budget():
    rule = StopRule("S3", max_items=3, hi=0.60, lo=0.20, thr=0.50, min_items=3)
    PS = _ps([[0.90, 0.90, 0.90, 0.90]])
    cost, _, reason = apply_stop(PS, rule)
    assert cost.tolist() == [3]
    assert reason.tolist() == [REASON_BUDGET]


def test_zero_items_stop_is_possible_and_explicit():
    """已答 0 题时若越过 hi/lo，规则允许 0 题停止；审计脚本必须能统计到。"""
    rule = StopRule("S3", max_items=5, hi=0.80, lo=0.10, thr=0.50)
    PS = _ps([[0.95, 0.95, 0.95, 0.95, 0.95, 0.95], [0.02, 0.02, 0.02, 0.02, 0.02, 0.02]])
    cost, pred, reason = apply_stop(PS, rule)
    assert cost.tolist() == [0, 0]
    assert pred.tolist() == [1, 0]
    assert reason.tolist() == [REASON_EARLY_POSITIVE, REASON_EARLY_NEGATIVE]


def test_min_items_one_prevents_zero_item_stop():
    rule = StopRule("S3", max_items=5, hi=0.80, lo=0.10, thr=0.50, min_items=1)
    PS = _ps([[0.95, 0.95, 0.95, 0.95, 0.95, 0.95]])
    cost, _, reason = apply_stop(PS, rule)
    assert cost.tolist() == [1]
    assert reason.tolist() == [REASON_EARLY_POSITIVE]


def test_apply_stop_matches_stepwise_decision_everywhere():
    rng = np.random.default_rng(11)
    PS = rng.random((200, 21))
    for mode in ("S0", "S1", "S2", "S3"):
        # 轨迹只有 20 步，max_items 不超过轨迹长度才能逐样本走通；
        # 超出轨迹的钳制行为由 test_max_items_beyond_trajectory_is_clamped 单独覆盖。
        for max_items in (0, 1, 5, 12, 20):
            for min_items in (0, 2, 6):
                for hi, lo, thr in ((0.7, 0.2, 0.5), (0.55, 0.45, 0.60), (0.9, 0.35, 0.30)):
                    rule = StopRule(mode, max_items, hi=hi, lo=lo, thr=thr, min_items=min_items)
                    cost, pred, reason = apply_stop(PS, rule)
                    ref = _stepwise(PS, rule)
                    assert cost.tolist() == ref[0]
                    assert pred.tolist() == ref[1]
                    assert reason.tolist() == ref[2]


def test_max_items_beyond_trajectory_is_clamped():
    rule = StopRule("S3", max_items=40, hi=0.95, lo=0.02, thr=0.50)
    PS = _ps([[0.5] * 11])
    cost, _, reason = apply_stop(PS, rule)
    assert cost.tolist() == [10]
    assert reason.tolist() == [REASON_BUDGET]


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        StopRule("S9", max_items=5)
