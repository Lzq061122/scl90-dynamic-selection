"""Phase 2 补做实验的契约测试：数据路径、标签口径、停止题量下限、贪心基线。"""

from __future__ import annotations

import numpy as np
import pytest

from p2.config import N_ITEMS

from scl90ml.config import ANALYSIS_READY, FACTOR_ITEMS, FACTOR_SIZE

from p2.labels import compute_label_versions
from p2.stopping_policy import StoppingRule


def test_default_data_path_exists():
    assert ANALYSIS_READY.is_file(), f"默认数据路径不存在: {ANALYSIS_READY}"


def _row(items: dict[int, int]) -> np.ndarray:
    row = np.zeros(N_ITEMS, dtype=np.int64)
    for item, value in items.items():
        row[item - 1] = value
    return row


def _items_keeping_each_factor_below_one(budget: int) -> dict[int, int]:
    """在保证每个主因子均分 < 1 的前提下放 budget 题作答 1 分。"""
    out: dict[int, int] = {}
    used = 0
    for name, items in FACTOR_ITEMS.items():
        for item in items[: FACTOR_SIZE[name] - 1]:
            if used >= budget:
                return out
            out[item] = 1
            used += 1
    return out


def _fill_keeping_factors_below_one(total_target: int) -> np.ndarray:
    """构造总分恰好为 total_target、每个主因子均分严格小于 1 的答卷。"""
    owner = {item: name for name, items in FACTOR_ITEMS.items() for item in items}
    used = {name: 0 for name in FACTOR_ITEMS}
    row = np.zeros(N_ITEMS, dtype=np.int64)
    remaining = total_target
    for item in range(1, N_ITEMS + 1):
        if remaining <= 0:
            break
        name = owner.get(item)
        room = (FACTOR_SIZE[name] - 1 - used[name]) if name is not None else 4
        value = min(4, remaining, room)
        if value <= 0:
            continue
        row[item - 1] = value
        remaining -= value
        if name is not None:
            used[name] += value
    if remaining != 0:
        pytest.skip("无法构造目标总分的答卷")
    return row


def test_pst_boundary_moves_between_r0_and_r_inclusive():
    # 43 题得 1 分、其余 0 分：总分 43（C1 否）、PST 恰为 43（C2 边界）、因子均分均 < 1（C3 否）
    answers = _items_keeping_each_factor_below_one(budget=43)
    assert len(answers) == 43
    X = np.vstack([_row(answers), _row(answers)])

    labels = compute_label_versions(X)

    assert labels["R0"].tolist() == [0, 0]
    assert labels["R_inclusive"].tolist() == [1, 1]
    assert labels["R_strict"].tolist() == [0, 0]


def test_total_boundary_separates_r0_from_r_strict():
    # 总分恰为 70（C1 边界）、PST 少于 43、因子均分均严格小于 1
    X = _fill_keeping_factors_below_one(70)[None, :].repeat(2, axis=0)
    assert X[0].sum() == 70
    assert int((X[0] > 0).sum()) <= 43

    labels = compute_label_versions(X)

    assert labels["R0"].tolist() == [1, 1]
    assert labels["R_strict"].tolist() == [0, 0]


def test_factor_boundary_separates_r0_from_r_strict():
    # 抑郁因子全部 13 题各 1 分：均分恰为 1（C3 边界），总分 13、PST 13 均不足以触发 C1/C2
    answers = {item: 1 for item in FACTOR_ITEMS["depression"]}
    X = _row(answers)[None, :].repeat(2, axis=0)

    labels = compute_label_versions(X)

    assert labels["R0"].tolist() == [1, 1]
    assert labels["R_strict"].tolist() == [0, 0]


def test_label_versions_are_nested():
    rng = np.random.default_rng(11)
    X = rng.integers(0, 5, size=(400, N_ITEMS))
    labels = compute_label_versions(X)
    assert np.all(labels["R_strict"] <= labels["R0"])
    assert np.all(labels["R0"] <= labels["R_inclusive"])
    assert labels["R0"].dtype == np.int64


def test_stopping_min_items_blocks_early_stop():
    rule = StoppingRule("dynamic", 20, hi=0.90, lo=0.10, min_items=3)
    assert rule.decide(0.99, 0) == ("ASK", None)
    assert rule.decide(0.99, 2) == ("ASK", None)
    assert rule.decide(0.99, 3) == ("STOP", 1)
    assert rule.decide(0.01, 3) == ("STOP", 0)


def test_stopping_min_items_does_not_delay_budget():
    rule = StoppingRule("dynamic", 2, hi=0.90, lo=0.10, min_items=5)
    assert rule.decide(0.50, 2) == ("STOP", 1)


def test_greedy_forward_returns_unique_1based_prefix():
    from p2.baselines import greedy_forward_order

    rng = np.random.default_rng(5)
    X_tr = rng.integers(0, 5, size=(120, 8))
    y_tr = (X_tr[:, 3] >= 2).astype(int)
    X_va = rng.integers(0, 5, size=(60, 8))
    y_va = (X_va[:, 3] >= 2).astype(int)

    order, history = greedy_forward_order(X_tr, y_tr, X_va, y_va, k_max=4)

    assert len(order) == 4 and len(history) == 4
    assert len(set(order)) == 4
    assert all(1 <= item <= 8 for item in order)


def test_sweep_stop_honours_min_items_floor():
    from p2.evaluation import sweep_stop

    PS = np.full((2, 11), 0.5)
    PS[:, 1] = 0.9  # 答完第 1 题就触发 hi
    y = np.array([1, 0])

    rows = sweep_stop(
        PS, y, item_cap=10, thrs=(0.5,), budgets=(8,), min_items_grid=(0, 3)
    )
    floored = [r["cost_mean"] for r in rows if r["min_items"] == 3]
    unfloored = [r["cost_mean"] for r in rows if r["min_items"] == 0]

    assert min(floored) >= 3.0
    assert min(unfloored) < 3.0


def test_l1_order_is_deterministic():
    from p2.baselines import l1_order

    # 高度共线的作答列会让 L1 解在近似的系数之间摆动；若不固定求解器随机种子，
    # 同一输入连续两次调用会给出不同题序。
    rng = np.random.default_rng(13)
    X_tr = np.clip(
        rng.integers(0, 5, size=(500, 1)) + rng.integers(-1, 2, size=(500, 40)), 0, 4
    )
    y_tr = (X_tr[:, :10].sum(axis=1) >= 18).astype(int)
    X_va = np.clip(
        rng.integers(0, 5, size=(200, 1)) + rng.integers(-1, 2, size=(200, 40)), 0, 4
    )
    y_va = (X_va[:, :10].sum(axis=1) >= 18).astype(int)

    orders = [tuple(l1_order(X_tr, y_tr, X_va, y_va)[0]) for _ in range(6)]

    assert len(set(orders)) == 1, "同一输入连续调用给出了不同题序（求解器未固定随机种子）"


def test_fixed_lr_curve_uses_exact_prefix_length():
    from p2.baselines import fixed_lr_curve

    rng = np.random.default_rng(6)
    X_tr = rng.integers(0, 5, size=(200, 6))
    y_tr = (X_tr[:, 1] + X_tr[:, 4] >= 4).astype(int)
    X_va = rng.integers(0, 5, size=(120, 6))
    y_va = (X_va[:, 1] + X_va[:, 4] >= 4).astype(int)
    order = [2, 5, 1, 3, 4, 6]

    rows = fixed_lr_curve(X_tr, y_tr, X_va, y_va, order, ks=(2, 4), thrs=(0.5,))

    assert [r["k"] for r in rows] == [2, 4]
    assert all(r["cost_mean"] == r["k"] for r in rows)
    assert all(set(r) == {"k", "thr", "cost_mean", "recall", "specificity", "balanced_accuracy"} for r in rows)
