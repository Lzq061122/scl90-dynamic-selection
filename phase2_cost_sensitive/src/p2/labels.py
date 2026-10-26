"""标签口径的三个冻结版本：R0 / R_inclusive / R_strict。

只看作答矩阵，不读题目语义。三套口径同时改变 C1/C2/C3 的边界符号，
因此 R_strict ⊆ R0 ⊆ R_inclusive 恒成立。
"""

from __future__ import annotations

import numpy as np

from scl90ml.config import (
    C1_TOTAL_THRESHOLD,
    C2_PST_THRESHOLD,
    C3_FACTOR_THRESHOLD,
    FACTOR_ITEMS,
    MAIN_FACTORS,
    N_ITEMS,
)

VERSIONS = ("R0", "R_inclusive", "R_strict")


def compute_label_versions(X: np.ndarray) -> dict[str, np.ndarray]:
    X = np.asarray(X, dtype=np.int64)
    if X.ndim != 2 or X.shape[1] != N_ITEMS:
        raise ValueError(f"expected (n, {N_ITEMS}) matrix, got {X.shape}")
    total = X.sum(axis=1)
    pst = (X > 0).sum(axis=1)
    max_factor_mean = np.column_stack(
        [X[:, np.array(FACTOR_ITEMS[name]) - 1].mean(axis=1) for name in MAIN_FACTORS]
    ).max(axis=1)

    def merge(c1, c2, c3):
        return (c1 | c2 | c3).astype(np.int64)

    return {
        "R0": merge(
            total >= C1_TOTAL_THRESHOLD,
            pst > C2_PST_THRESHOLD,
            max_factor_mean >= C3_FACTOR_THRESHOLD,
        ),
        "R_inclusive": merge(
            total >= C1_TOTAL_THRESHOLD,
            pst >= C2_PST_THRESHOLD,
            max_factor_mean >= C3_FACTOR_THRESHOLD,
        ),
        "R_strict": merge(
            total > C1_TOTAL_THRESHOLD,
            pst > C2_PST_THRESHOLD,
            max_factor_mean > C3_FACTOR_THRESHOLD,
        ),
    }
