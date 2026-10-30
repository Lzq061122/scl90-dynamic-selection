"""机制 8：划分必须先于任何遮蔽/采样。

同一答卷模式视为一组，组不跨集合；fit / inner-val 只在外层 train 内部产生。
"""

from __future__ import annotations

import numpy as np

import p3.split as split_mod


def toy_data(n_patterns: int = 40, repeats: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    patterns = rng.integers(0, 5, size=(n_patterns, 6))
    labels = (patterns.sum(axis=1) >= 12).astype(np.int64)
    X = np.repeat(patterns, repeats, axis=0)
    y = np.repeat(labels, repeats)
    order = rng.permutation(len(y))
    return X[order], y[order]


def test_four_splits_are_disjoint_and_complete():
    X, y = toy_data()
    s = split_mod.build_splits(X, y, seed=7)
    blocks = [s.fit, s.inner_val, s.outer_val, s.outer_test]
    all_idx = np.concatenate(blocks)
    assert len(np.unique(all_idx)) == len(all_idx)
    assert set(all_idx.tolist()) == set(range(len(y)))
    for block in blocks:
        assert len(block) > 0


def test_no_pattern_crosses_splits():
    X, y = toy_data()
    s = split_mod.build_splits(X, y, seed=7)
    groups = split_mod.pattern_group_ids(X)
    owner = {}
    for name, block in (
        ("fit", s.fit),
        ("inner", s.inner_val),
        ("val", s.outer_val),
        ("test", s.outer_test),
    ):
        for gid in np.unique(groups[block]):
            assert gid not in owner, f"group {gid} appears in {owner.get(gid)} and {name}"
            owner[gid] = name


def test_inner_val_is_carved_out_of_train_only():
    X, y = toy_data()
    s = split_mod.build_splits(X, y, seed=7)
    labels = split_mod.assign_outer_labels(X, y, seed=7)
    train = np.where(labels == "train")[0]
    assert set(np.concatenate([s.fit, s.inner_val]).tolist()) == set(train.tolist())
    assert len(np.intersect1d(s.inner_val, s.outer_test)) == 0


def test_splits_are_deterministic():
    X, y = toy_data()
    a = split_mod.build_splits(X, y, seed=11)
    b = split_mod.build_splits(X, y, seed=11)
    for field in ("fit", "inner_val", "outer_val", "outer_test"):
        assert np.array_equal(getattr(a, field), getattr(b, field))


def test_different_seeds_change_assignment():
    X, y = toy_data()
    a = split_mod.build_splits(X, y, seed=11)
    b = split_mod.build_splits(X, y, seed=12)
    assert not np.array_equal(a.outer_test, b.outer_test)


def test_group_ids_are_pattern_based_not_row_based():
    X = np.array([[1, 2], [1, 2], [3, 4]])
    groups = split_mod.pattern_group_ids(X)
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]
