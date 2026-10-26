"""四策略网格与选参的契约测试。"""

from __future__ import annotations

import numpy as np
import pytest

from p21.policy_eval import classify_target, evaluate_policy, mode_grid, select_constrained, sweep_policy


def _PS(rows):
    return np.asarray(rows, dtype=float)


def test_mode_grid_only_enumerates_used_parameters():
    hi = (0.55, 0.70)
    lo = (0.10, 0.30)
    thrs = (0.30, 0.50)
    assert len(mode_grid("S0", hi, lo, thrs)) == 2
    assert len(mode_grid("S1", hi, lo, thrs)) == 2 * 2
    assert len(mode_grid("S2", hi, lo, thrs)) == 2 * 2
    # S3 只保留 lo < hi 的组合：(0.55,0.10),(0.55,0.30),(0.70,0.10),(0.70,0.30)
    assert len(mode_grid("S3", hi, lo, thrs)) == 4 * 2
    assert all(h == 2.0 and l == -1.0 for h, l, _ in mode_grid("S0", hi, lo, thrs))
    assert all(l == -1.0 for _, l, _ in mode_grid("S1", hi, lo, thrs))
    assert all(h == 2.0 for h, _, _ in mode_grid("S2", hi, lo, thrs))


def test_s0_rows_have_no_early_stop():
    rng = np.random.default_rng(3)
    PS = rng.random((50, 6))
    y = (rng.random(50) > 0.5).astype(int)
    rows = sweep_policy(PS, y, "S0", budgets=(1, 3, 5), hi_grid=(0.55,), lo_grid=(0.1,), thrs=(0.30, 0.50))
    assert rows
    for r in rows:
        assert r["early_pos_rate"] == 0.0
        assert r["early_neg_rate"] == 0.0
        assert r["cost_mean"] == r["max_items"]


def test_s1_never_reports_early_negative():
    PS = _PS([[0.02, 0.02, 0.02, 0.02], [0.90, 0.90, 0.90, 0.90]])
    y = np.array([1, 1])
    rows = sweep_policy(PS, y, "S1", budgets=(3,), hi_grid=(0.70,), lo_grid=(0.10,), thrs=(0.50,))
    assert all(r["early_neg_rate"] == 0.0 for r in rows)


def test_s2_never_reports_early_positive():
    PS = _PS([[0.02, 0.02, 0.02, 0.02], [0.90, 0.90, 0.90, 0.90]])
    y = np.array([0, 1])
    rows = sweep_policy(PS, y, "S2", budgets=(3,), hi_grid=(0.55,), lo_grid=(0.10,), thrs=(0.50,))
    assert all(r["early_pos_rate"] == 0.0 for r in rows)


def test_select_prefers_cheapest_feasible():
    rows = [
        {"cost_mean": 5.0, "recall": 0.95, "specificity": 0.85},
        {"cost_mean": 3.0, "recall": 0.96, "specificity": 0.81},
        {"cost_mean": 2.0, "recall": 0.90, "specificity": 0.99},
    ]
    best = select_constrained(rows, 0.95, 0.80)
    assert best["cost_mean"] == 3.0
    assert select_constrained(rows, 0.99, 0.80) is None


def test_evaluate_policy_reports_zero_item_rate():
    PS = _PS([[0.99, 0.99, 0.99], [0.02, 0.02, 0.02], [0.50, 0.70, 0.70]])
    y = np.array([1, 0, 1])
    cfg = {"mode": "S3", "max_items": 2, "hi": 0.80, "lo": 0.10, "thr": 0.50}
    m = evaluate_policy(PS, y, cfg)
    assert m["zero_item_rate"] == pytest.approx(2 / 3)
    assert m["early_pos_rate"] == pytest.approx(1 / 3)
    assert m["early_neg_rate"] == pytest.approx(1 / 3)
    assert m["cost_mean"] == pytest.approx(2 / 3)


def test_classify_target_covers_four_cases():
    assert classify_target(None, None, 0.95, 0.80) == "val_infeasible"
    assert (
        classify_target({"cost_mean": 5.0}, {"recall": 0.90, "specificity": 0.85}, 0.95, 0.80)
        == "test_below_target"
    )
    assert (
        classify_target({"cost_mean": 5.0}, {"recall": 0.96, "specificity": 0.79}, 0.95, 0.80)
        == "test_below_target"
    )
    assert (
        classify_target({"cost_mean": 5.0}, {"recall": 0.96, "specificity": 0.85}, 0.95, 0.80)
        == "test_meets"
    )
