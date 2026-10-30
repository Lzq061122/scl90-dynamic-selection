"""R0 独立实现与既有实现的逐位对拍，以及指标 NA 语义（机制 8 的一部分）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.constants import N_ITEMS
from p3.scoring import (
    Confusion,
    confusion,
    metrics_from_confusion,
    r0_detail,
    r0_labels,
    safe_ratio,
)

from scl90ml.config import FACTOR_ITEMS, MAIN_FACTORS
from scl90ml.data import compute_r0_labels


def test_r0_matches_reference_on_random_responses():
    rng = np.random.default_rng(20261030)
    X = rng.integers(0, 5, size=(400, N_ITEMS))
    ours = r0_labels(X)
    ref = compute_r0_labels(X)
    np.testing.assert_array_equal(ours, ref["y"])
    for i in range(X.shape[0]):
        detail = r0_detail(X[i])
        assert detail["y"] == int(ref["y"][i])
        assert detail["c1"] == int(ref["c1"][i])
        assert detail["c2"] == int(ref["c2"][i])
        assert detail["c3"] == int(ref["c3"][i])
        assert detail["total"] == int(ref["total"][i])
        assert detail["pst"] == int(ref["pst"][i])


def test_all_zero_is_negative_and_all_four_is_positive():
    zero = np.zeros(N_ITEMS, dtype=np.int64)
    four = np.full(N_ITEMS, 4, dtype=np.int64)
    assert r0_detail(zero)["y"] == 0
    assert r0_detail(four)["y"] == 1


def test_total_threshold_boundary_is_inclusive():
    x = np.zeros(N_ITEMS, dtype=np.int64)
    x[:17] = 4  # 68 分，17 题正分
    assert r0_detail(x)["total"] == 68
    x[0] = 2  # 若把 4 降为 2 则总分 66
    assert r0_detail(x)["total"] == 66
    bumped = np.zeros(N_ITEMS, dtype=np.int64)
    bumped[:17] = 4
    bumped[17] = 2  # 总分 70，正分 18 题
    assert r0_detail(bumped)["total"] == 70
    assert r0_detail(bumped)["c1"] == 1
    assert r0_detail(bumped)["y"] == 1


def test_positive_item_count_threshold_is_strict_greater_than_43():
    x = np.zeros(N_ITEMS, dtype=np.int64)
    x[:43] = 1
    detail = r0_detail(x)
    assert detail["pst"] == 43
    assert detail["c2"] == 0
    x[43] = 1
    assert r0_detail(x)["pst"] == 44
    assert r0_detail(x)["c2"] == 1


def test_factor_mean_threshold_is_inclusive_at_exactly_one():
    x = np.zeros(N_ITEMS, dtype=np.int64)
    items = FACTOR_ITEMS[MAIN_FACTORS[0]]
    for item in items:
        x[item - 1] = 1
    detail = r0_detail(x)
    assert detail["c3"] == 1
    assert detail["y"] == 1
    # 低于 1 时不满足
    x[items[-1] - 1] = 0
    assert r0_detail(x)["c3"] == 0


def test_other_items_only_affect_total_and_positive_count():
    x = np.zeros(N_ITEMS, dtype=np.int64)
    base = r0_detail(x)
    other = [19, 44, 59, 60, 64, 66, 89]
    for item in other:
        x[item - 1] = 1
    after = r0_detail(x)
    assert after["total"] - base["total"] == len(other)
    assert after["pst"] - base["pst"] == len(other)
    assert after["c3"] == base["c3"] == 0


def test_safe_ratio_returns_none_for_empty_denominator():
    assert safe_ratio(1, 0) is None
    assert safe_ratio(0, 0) is None
    assert safe_ratio(1, 2) == 0.5


def test_metrics_are_na_when_confusion_cell_is_empty():
    metrics = metrics_from_confusion(Confusion(tp=0, fn=0, tn=5, fp=0))
    assert metrics["recall"] is None
    assert metrics["ppv"] is None
    assert metrics["balanced_accuracy"] is None
    assert metrics["specificity"] == 1.0


def test_confusion_counts_each_quadrant():
    pred = np.array([1, 0, 1, 0, 0])
    label = np.array([1, 1, 0, 0, 1])
    cf = confusion(pred, label)
    assert (cf.tp, cf.fn, cf.tn, cf.fp) == (1, 2, 1, 1)


def test_r0_rejects_malformed_input():
    with pytest.raises(ValueError):
        r0_detail([0] * 89)
    with pytest.raises(ValueError):
        r0_detail([5] * 90)
    with pytest.raises(ValueError):
        r0_labels(np.zeros((3, 89), dtype=np.int64))
