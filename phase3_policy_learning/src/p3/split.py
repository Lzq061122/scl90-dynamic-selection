"""数据划分：以完全相同的答卷模式为组，组不跨集合。

外层沿用 `scl90ml.splits.stratified_group_split` 的 70/15/15；
fit / inner-val 只在外层 train 内部产生，外层 val/test 永不参与拟合或阈值搜索。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scl90ml.splits import stratified_group_split

from .constants import SPLIT_SEED


def pattern_group_ids(X) -> np.ndarray:
    """同一答卷模式（90 题取值全同）划为同一组。"""
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError("X must be a 2-D matrix")
    _, inverse = np.unique(arr, axis=0, return_inverse=True)
    return inverse.astype(np.int64)


def _group_two_way(y, groups, *, seed: int, frac_first: float) -> np.ndarray:
    """按组、按标签分层切成两块，返回每行的 0/1。"""
    y = np.asarray(y)
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(uniq)
    g_label = np.empty(n_groups, dtype=np.int64)
    g_size = np.zeros(n_groups, dtype=np.int64)

    for gi in range(n_groups):
        member = inverse == gi
        labels = np.unique(y[member])
        if len(labels) != 1:
            raise ValueError("group contains inconsistent labels")
        g_label[gi] = labels[0]
        g_size[gi] = int(member.sum())

    rng = np.random.default_rng(seed)
    assign = np.full(n_groups, 1, dtype=np.int64)
    for cls in np.unique(g_label):
        gids = np.where(g_label == cls)[0]
        rng.shuffle(gids)
        gids = gids[np.argsort(-g_size[gids], kind="stable")]
        target = float(frac_first) * float(g_size[gids].sum())
        filled = 0
        for gid in gids:
            if filled + g_size[gid] / 2.0 <= target:
                assign[gid] = 0
                filled += int(g_size[gid])
    return assign[inverse]


def assign_outer_labels(X, y, *, seed: int = SPLIT_SEED) -> np.ndarray:
    """返回每行的外层标签（train / val / test）。"""
    arr_y = np.asarray(y)
    if len(arr_y) != len(np.asarray(X)):
        raise ValueError("X and y must have the same length")
    return stratified_group_split(arr_y, pattern_group_ids(X), seed)


@dataclass(frozen=True)
class SplitIndices:
    fit: np.ndarray
    inner_val: np.ndarray
    outer_val: np.ndarray
    outer_test: np.ndarray


def build_splits(
    X,
    y,
    *,
    seed: int = SPLIT_SEED,
    inner_fraction: float = 0.15,
) -> SplitIndices:
    if not 0.0 < inner_fraction < 1.0:
        raise ValueError("inner_fraction must lie in (0, 1)")
    arr_X = np.asarray(X)
    arr_y = np.asarray(y)
    if len(arr_X) != len(arr_y):
        raise ValueError("X and y must have the same length")

    groups = pattern_group_ids(arr_X)
    labels = stratified_group_split(arr_y, groups, seed)
    index = np.arange(len(arr_y))
    train_index = index[labels == "train"]
    if len(train_index) == 0:
        raise ValueError("outer split produced an empty train set")

    inner = _group_two_way(
        arr_y[train_index],
        groups[train_index],
        seed=seed + 1,
        frac_first=1.0 - inner_fraction,
    )
    fit_index = train_index[inner == 0]
    inner_index = train_index[inner == 1]
    if len(fit_index) == 0 or len(inner_index) == 0:
        raise ValueError("inner split produced an empty set")

    return SplitIndices(
        fit=fit_index,
        inner_val=inner_index,
        outer_val=index[labels == "val"],
        outer_test=index[labels == "test"],
    )


__all__ = ["SplitIndices", "assign_outer_labels", "build_splits", "pattern_group_ids"]
