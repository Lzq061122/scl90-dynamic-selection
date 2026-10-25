"""数据读取、R0 标签与重复模式标识。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ANALYSIS_READY,
    C1_TOTAL_THRESHOLD,
    C2_PST_THRESHOLD,
    C3_FACTOR_THRESHOLD,
    FACTOR_ITEMS,
    ITEM_COLS,
    MAIN_FACTORS,
    N_ITEMS,
)


def compute_r0_labels(X: np.ndarray) -> dict[str, np.ndarray]:
    """按 phase2_design 冻结的 R0 口径计算总体阳性标签。"""
    X = np.asarray(X, dtype=np.int64)
    if X.ndim != 2 or X.shape[1] != N_ITEMS:
        raise ValueError(f"expected (n, {N_ITEMS}) matrix, got {X.shape}")
    total = X.sum(axis=1)
    pst = (X > 0).sum(axis=1)
    factor_means = np.column_stack(
        [X[:, np.array(FACTOR_ITEMS[name]) - 1].mean(axis=1) for name in MAIN_FACTORS]
    )
    max_factor_mean = factor_means.max(axis=1)
    c1 = total >= C1_TOTAL_THRESHOLD
    c2 = pst > C2_PST_THRESHOLD
    c3 = max_factor_mean >= C3_FACTOR_THRESHOLD
    y = (c1 | c2 | c3).astype(np.int64)
    return {
        "y": y,
        "c1": c1.astype(np.int64),
        "c2": c2.astype(np.int64),
        "c3": c3.astype(np.int64),
        "total": total.astype(np.int64),
        "pst": pst.astype(np.int64),
        "max_factor_mean": max_factor_mean,
    }


def pattern_hash(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.int64)
    out = np.empty(X.shape[0], dtype=object)
    for i, row in enumerate(X):
        out[i] = hashlib.blake2b(row.astype(np.uint8).tobytes(), digest_size=16).hexdigest()
    return out


def load_dataset(path: Path = ANALYSIS_READY) -> tuple[pd.DataFrame, np.ndarray, dict]:
    df = pd.read_csv(path)
    missing = [c for c in ITEM_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"missing item columns: {missing}")
    X = df[ITEM_COLS].to_numpy(dtype=np.int64)
    if X.min() < 0 or X.max() > 4:
        raise ValueError("item values outside 0-4")
    labels = compute_r0_labels(X)
    hashes = pattern_hash(X)
    df = df.copy()
    df["record_id"] = np.arange(len(df), dtype=np.int64)
    df["pattern_hash"] = hashes
    df["label"] = labels["y"]
    df["all_zero"] = (X.sum(axis=1) == 0).astype(np.int64)
    df["r0_total"] = labels["total"]
    df["r0_pst"] = labels["pst"]
    df["r0_max_factor_mean"] = labels["max_factor_mean"]
    group_sizes = pd.Series(hashes).map(pd.Series(hashes).value_counts())
    df["pattern_group_size"] = group_sizes.to_numpy(dtype=np.int64)
    return df, X, labels


def split_summary(df: pd.DataFrame, split: np.ndarray) -> pd.DataFrame:
    rows = []
    for name in ("train", "val", "test"):
        m = split == name
        rows.append(
            {
                "split": name,
                "n_records": int(m.sum()),
                "n_positive": int(df.loc[m, "label"].sum()),
                "positive_rate": float(df.loc[m, "label"].mean()),
                "n_unique_patterns": int(df.loc[m, "pattern_hash"].nunique()),
                "n_all_zero": int(df.loc[m, "all_zero"].sum()),
                "n_records_in_dup_groups": int((df.loc[m, "pattern_group_size"] > 1).sum()),
            }
        )
    return pd.DataFrame(rows)
