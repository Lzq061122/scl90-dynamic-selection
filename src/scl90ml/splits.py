"""数据划分：以完全相同的答卷模式为组，避免重复模式跨集合泄漏。"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .config import TRAIN_FRAC, VAL_FRAC


def stratified_group_split(
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    fractions: tuple[float, float, float] = (TRAIN_FRAC, VAL_FRAC, 0.15),
) -> np.ndarray:
    """按组划分，组内标签必须一致；在每个标签层内按记录数逼近目标比例。"""
    y = np.asarray(y)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    n_groups = len(uniq)
    g_label = np.empty(n_groups, dtype=np.int64)
    g_size = np.zeros(n_groups, dtype=np.int64)

    for gi in range(n_groups):
        mask = inv == gi
        labels = np.unique(y[mask])
        if len(labels) != 1:
            raise ValueError("group contains inconsistent labels")
        g_label[gi] = labels[0]
        g_size[gi] = mask.sum()

    rng = np.random.default_rng(seed)
    assign = np.full(n_groups, -1, dtype=np.int64)

    for cls in np.unique(g_label):
        gids = np.where(g_label == cls)[0]
        rng.shuffle(gids)
        gids = gids[np.argsort(-g_size[gids], kind="stable")]
        target = np.array(fractions, dtype=float) * g_size[gids].sum()
        filled = np.zeros(3, dtype=float)
        for gid in gids:
            split_idx = int(np.argmax(target - filled))
            assign[gid] = split_idx
            filled[split_idx] += g_size[gid]

    names = np.array(["train", "val", "test"])
    return names[assign[inv]]


def random_record_split(
    y: np.ndarray,
    seed: int,
    val_size: float = VAL_FRAC,
    test_size: float = 0.15,
) -> np.ndarray:
    """普通分层随机划分（不做重复模式分组），仅用于敏感性对照。"""
    y = np.asarray(y)
    idx = np.arange(len(y))
    holdout_size = val_size + test_size
    train_idx, hold_idx = train_test_split(
        idx, test_size=holdout_size, random_state=seed, stratify=y
    )
    val_idx, test_idx = train_test_split(
        hold_idx,
        test_size=test_size / holdout_size,
        random_state=seed + 1,
        stratify=y[hold_idx],
    )
    split = np.empty(len(y), dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"
    split[test_idx] = "test"
    return split.astype(str)


def first_record_per_group(groups: np.ndarray) -> np.ndarray:
    groups = np.asarray(groups)
    _, first = np.unique(groups, return_index=True)
    return np.sort(first)
