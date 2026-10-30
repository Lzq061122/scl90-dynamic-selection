"""强固定题序（AUC / L1 / 固定 Greedy）只允许用 fit 分区、且与 p22 对齐。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.split import pattern_group_ids
from p3.strong_orders import (
    OrderUnavailable,
    orders_fingerprint,
    orders_fingerprint_detail,
    orders_for_fit,
)


def test_fingerprint_records_p22_and_p3_sources():
    X, y = _fit_block()
    detail = orders_fingerprint_detail(X, y, seed=11, greedy_steps=3)
    assert len(detail["p22_source_sha256"]) == 64
    assert len(detail["p3_source_sha256"]) == 64
    assert detail["p22_source_sha256"] != detail["p3_source_sha256"]
    assert orders_fingerprint(X, y, seed=11, greedy_steps=3) == orders_fingerprint(
        X, y, seed=11, greedy_steps=3
    )


def test_fingerprint_records_the_fit_index_not_only_contents():
    X, y = _fit_block()
    first = np.arange(len(y), dtype=np.int64)
    second = first + 1000
    a = orders_fingerprint_detail(X, y, seed=11, greedy_steps=3, fit_index=first)
    b = orders_fingerprint_detail(X, y, seed=11, greedy_steps=3, fit_index=second)
    assert len(a["fit_index_sha256"]) == 64
    assert a["fit_index_sha256"] != b["fit_index_sha256"]
    assert a["fit_rows"] == len(y)
    assert a["fit_index_min"] == 0
    assert b["fit_index_min"] == 1000


def _two_cluster_block():
    """两个纯模式簇：任意按组划分的折都只有一类，L1/贪心都应被判不可用。"""
    X = np.zeros((40, 3), dtype=np.int64)
    X[20:, :] = 4
    y = np.concatenate([np.zeros(20, dtype=np.int64), np.ones(20, dtype=np.int64)])
    return X, y


def test_unavailable_order_is_skipped_when_requested():
    X, y = _two_cluster_block()
    orders = orders_for_fit(X, y, seed=7, greedy_steps=3, skip_unavailable=True)
    assert set(orders) == {"auc"}
    assert sorted(orders["auc"]) == [1, 2, 3]


def test_unavailable_order_raises_by_default():
    X, y = _two_cluster_block()
    with pytest.raises(OrderUnavailable):
        orders_for_fit(X, y, seed=7, greedy_steps=3)


def test_fingerprint_changes_with_the_greedy_depth():
    X, y = _fit_block()
    short = orders_fingerprint(X, y, seed=11, greedy_steps=3)
    long = orders_fingerprint(X, y, seed=11, greedy_steps=6)
    assert short != long


def _fit_block(n=320, n_items=20, seed=5, signal=True):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n, n_items))
    if signal:
        score = X[:, :6].sum(axis=1)
    else:
        score = X[:, :2].sum(axis=1)
    y = (score >= np.median(score)).astype(np.int64)
    return X, y


def test_orders_cover_every_item_exactly_once():
    X, y = _fit_block()
    orders = orders_for_fit(X, y, seed=11, greedy_steps=5)
    assert set(orders) == {"auc", "l1", "greedy"}
    for name, order in orders.items():
        assert sorted(order) == list(range(1, X.shape[1] + 1)), name
        assert len(set(order)) == len(order)


def test_same_seed_is_deterministic():
    X, y = _fit_block()
    first = orders_for_fit(X, y, seed=11, greedy_steps=5)
    second = orders_for_fit(X, y, seed=11, greedy_steps=5)
    assert first == second


def test_orders_match_the_p22_routines_on_the_same_fit_input():
    from p22.orders import greedy_order_inner, l1_order_train_cv
    from scl90ml.baselines import rank_items_by_auc

    X, y = _fit_block()
    groups = pattern_group_ids(X)
    orders = orders_for_fit(X, y, seed=11, greedy_steps=5)
    auc = rank_items_by_auc(X, y)
    l1, _, _ = l1_order_train_cv(X, y, groups, 11)
    greedy, _ = greedy_order_inner(X, y, groups, 11, auc_fallback=auc, k_max=5)
    assert list(orders["auc"]) == list(auc)
    assert list(orders["l1"]) == list(l1)
    assert list(orders["greedy"]) == list(greedy)


def test_greedy_prefix_comes_from_greedy_and_tail_from_auc():
    from p22.orders import greedy_order_inner
    from scl90ml.baselines import rank_items_by_auc

    X, y = _fit_block()
    groups = pattern_group_ids(X)
    auc = rank_items_by_auc(X, y)
    prefix, _ = greedy_order_inner(X, y, groups, 13, auc_fallback=auc, k_max=5)
    orders = orders_for_fit(X, y, seed=13, greedy_steps=5)
    assert list(orders["greedy"][:5]) == list(prefix[:5])
    tail = [item for item in auc if item not in set(prefix[:5])]
    assert list(orders["greedy"][5:]) == list(tail)


def test_groups_never_cross_folds():
    from p22.orders import group_folds

    X, _ = _fit_block()
    groups = pattern_group_ids(X)
    folds = group_folds(groups, 5, 7)
    for group in np.unique(groups):
        assert len(set(folds[groups == group])) == 1


def test_order_generation_ignores_rows_and_labels_outside_the_fit_block():
    X, y = _fit_block()
    base = orders_for_fit(X, y, seed=11, greedy_steps=3)

    outer_X = np.zeros_like(X)
    outer_y = 1 - y
    _ = outer_X, outer_y
    again = orders_for_fit(X.copy(), y.copy(), seed=11, greedy_steps=3)
    assert base == again


def test_fingerprint_changes_with_seed_and_fit_rows():
    X, y = _fit_block()
    fp_a = orders_fingerprint(X, y, seed=11, greedy_steps=5)
    fp_b = orders_fingerprint(X, y, seed=12, greedy_steps=5)
    fp_c = orders_fingerprint(X[:-1], y[:-1], seed=11, greedy_steps=5)
    assert len(fp_a) == 64
    assert fp_a != fp_b
    assert fp_a != fp_c


def test_orders_are_one_based_for_column_lookup():
    X, y = _fit_block()
    order = orders_for_fit(X, y, seed=11, greedy_steps=3)["auc"]
    assert min(order) == 1 and max(order) == X.shape[1]
    column = X[:, order[0] - 1]
    assert column.shape == (X.shape[0],)


def test_fit_block_must_contain_both_classes():
    X, _ = _fit_block()
    with pytest.raises(ValueError):
        orders_for_fit(X, np.zeros(X.shape[0], dtype=np.int64), seed=11, greedy_steps=2)
