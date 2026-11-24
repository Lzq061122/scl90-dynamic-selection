"""只读数据加载、R0 分量、互斥分组与冻结划分复现。

设计原则
--------
1. 原始数据只读：本模块只读取 `ANALYSIS_READY`，不写回、不改名、不改列。
2. 标签口径不重定义：C1/C2/C3 与 `scl90ml.data.compute_r0_labels` 逐位一致，
   由 `tests/test_labels_groups.py` 对拍。
3. 划分复现：`frozen_split` 是 `scl90ml.splits.stratified_group_split` 的独立
   重实现，用主种子 20261021 复现后与历史测试集记录逐条对拍。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    ANALYSIS_READY,
    C1_TOTAL_THRESHOLD,
    C2_PST_THRESHOLD,
    C3_FACTOR_THRESHOLD,
    FACTOR_ITEMS,
    GROUP_BIT_TO_CODE,
    ITEM_COL,
    MAIN_FACTORS,
    N_ITEMS,
    SPLIT_FRACTIONS,
)


@dataclass(frozen=True)
class Dataset:
    """一次加载后的只读数据视图。"""

    frame: pd.DataFrame          # 含 record_id / pattern_hash / 标签列
    X: np.ndarray                # (n, 90) int8，0–4
    y: np.ndarray                # (n,) int8，R0 总体阳性
    c1: np.ndarray
    c2: np.ndarray
    c3: np.ndarray
    total: np.ndarray
    pst: np.ndarray
    max_factor_mean: np.ndarray
    group: np.ndarray            # (n,) int8，0..7
    sha256: str

    def __len__(self) -> int:
        return int(self.X.shape[0])


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_components(X: np.ndarray) -> dict[str, np.ndarray]:
    """按冻结 R0 口径计算三个判定条件与派生量。

    返回 c1/c2/c3（0/1）、total（总分，0–4 编码）、pst（阳性题数）、
    factor_means（n×9，0–4 编码均分）、max_factor_mean。
    """
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != N_ITEMS:
        raise ValueError(f"expected (n, {N_ITEMS}) matrix, got {X.shape}")
    if X.min() < 0 or X.max() > 4:
        raise ValueError("item values must be within 0..4")
    total = X.sum(axis=1)
    pst = (X > 0).sum(axis=1)
    factor_means = np.column_stack(
        [X[:, np.asarray(FACTOR_ITEMS[name]) - 1].mean(axis=1) for name in MAIN_FACTORS]
    )
    max_factor_mean = factor_means.max(axis=1)
    c1 = (total >= C1_TOTAL_THRESHOLD).astype(np.int8)
    c2 = (pst > C2_PST_THRESHOLD).astype(np.int8)
    c3 = (max_factor_mean >= C3_FACTOR_THRESHOLD).astype(np.int8)
    return {
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "total": total.astype(np.int64),
        "pst": pst.astype(np.int64),
        "factor_means": factor_means,
        "max_factor_mean": max_factor_mean.astype(np.float64),
    }


def group_codes(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> np.ndarray:
    """互斥分组：按任务书表 1 映射 (c1,c2,c3) -> G0..G7。

    G1=仅 C1、G2=仅 C2、G3=仅 C3、G4=C1C2、G5=C1C3、G6=C2C3、G7=三项全满足。
    注意这不是二进制编号：位值 3=(0,1,1) 对应 G6，位值 4=(1,0,0) 对应 G1。
    """
    c1 = np.asarray(c1).astype(np.int8)
    c2 = np.asarray(c2).astype(np.int8)
    c3 = np.asarray(c3).astype(np.int8)
    bit = (4 * c1 + 2 * c2 + c3).astype(np.int64)
    table = np.asarray(GROUP_BIT_TO_CODE, dtype=np.int8)
    return table[bit]


def pattern_hash(X: np.ndarray) -> np.ndarray:
    """完整答卷模式哈希（BLAKE2b-16），用于防重复模式跨集合泄漏。"""
    X = np.asarray(X).astype(np.uint8)
    out = np.empty(X.shape[0], dtype=object)
    for i, row in enumerate(X):
        out[i] = hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest()
    return out


def load_dataset(path=ANALYSIS_READY, verify_sha: bool = True) -> Dataset:
    """加载清洗后的分析用数据（只读）。

    校验：行数、题列、取值域、可选 SHA256。
    """
    sha = sha256_file(path) if verify_sha else ""
    df = pd.read_csv(path)
    cols = [ITEM_COL.format(i) for i in range(1, N_ITEMS + 1)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"missing item columns: {missing}")
    if df[cols].isna().any().any():
        raise ValueError("item columns contain NaN")
    X = df[cols].to_numpy()
    if not np.issubdtype(X.dtype, np.integer):
        raise ValueError("item values must be integers (no silent truncation)")
    X = X.astype(np.int8)

    comp = compute_components(X)
    group = group_codes(comp["c1"], comp["c2"], comp["c3"])
    y = (group > 0).astype(np.int8)

    hashes = pattern_hash(X)
    frame = pd.DataFrame(
        {
            "record_id": np.arange(len(df), dtype=np.int64),
            "pattern_hash": hashes,
            "y": y,
            "c1": comp["c1"],
            "c2": comp["c2"],
            "c3": comp["c3"],
            "group": group,
            "total": comp["total"],
            "pst": comp["pst"],
            "max_factor_mean": comp["max_factor_mean"],
            "all_zero": (comp["total"] == 0).astype(np.int8),
        }
    )
    sizes = pd.Series(hashes).map(pd.Series(hashes).value_counts())
    frame["pattern_group_size"] = sizes.to_numpy(dtype=np.int64)

    return Dataset(
        frame=frame,
        X=X,
        y=y,
        c1=comp["c1"],
        c2=comp["c2"],
        c3=comp["c3"],
        total=comp["total"],
        pst=comp["pst"],
        max_factor_mean=comp["max_factor_mean"],
        group=group,
        sha256=sha,
    )


# --------------------------------------------------------------------------
# 冻结划分的独立重实现
# --------------------------------------------------------------------------
def frozen_split(
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    fractions: tuple[float, float, float] = SPLIT_FRACTIONS,
) -> np.ndarray:
    """按完整答卷模式分组的 70/15/15 划分（与 `stratified_group_split` 同算法）。

    规则：组内标签必须一致；在每个标签层内先随机打乱组，再按组大小降序
    依次放入当前缺口最大的集合，使记录数逼近目标比例。测试集绝不与训练集
    共享同一作答模式。
    """
    y = np.asarray(y).astype(np.int64)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    n_groups = len(uniq)
    g_label = np.empty(n_groups, dtype=np.int64)
    g_size = np.zeros(n_groups, dtype=np.int64)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(n_groups + 1))
    for gi in range(n_groups):
        idx = order[bounds[gi] : bounds[gi + 1]]
        labels = np.unique(y[idx])
        if len(labels) != 1:
            raise ValueError("group contains inconsistent labels (pattern hash collision?)")
        g_label[gi] = labels[0]
        g_size[gi] = idx.size

    rng = np.random.default_rng(seed)
    assign = np.full(n_groups, -1, dtype=np.int64)
    for cls in np.unique(g_label):
        gids = np.where(g_label == cls)[0]
        rng.shuffle(gids)
        gids = gids[np.argsort(-g_size[gids], kind="stable")]
        target = np.asarray(fractions, dtype=float) * g_size[gids].sum()
        filled = np.zeros(3, dtype=float)
        for gid in gids:
            split_idx = int(np.argmax(target - filled))
            assign[gid] = split_idx
            filled[split_idx] += g_size[gid]

    names = np.asarray(["train", "val", "test"])
    return names[assign[inv]]


def split_indices(split: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.where(split == name)[0] for name in ("train", "val", "test")}


def split_summary(frame: pd.DataFrame, split: np.ndarray) -> pd.DataFrame:
    rows = []
    for name in ("train", "val", "test"):
        m = split == name
        part = frame.loc[m]
        rows.append(
            {
                "split": name,
                "n_records": int(m.sum()),
                "n_positive": int(part["y"].sum()),
                "positive_rate": float(part["y"].mean()),
                "n_unique_patterns": int(part["pattern_hash"].nunique()),
                "n_all_zero": int(part["all_zero"].sum()),
                "n_records_in_dup_groups": int((part["pattern_group_size"] > 1).sum()),
            }
        )
    return pd.DataFrame(rows)
