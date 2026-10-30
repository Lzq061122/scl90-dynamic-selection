"""R0 评分与聚合指标。

R0 在这里用逐行 Python 循环独立实现，不复用 `scl90ml.data.compute_r0_labels`
的向量化路径，以便两套算法真正互为对拍。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (
    FACTOR_ITEMS,
    FACTOR_THRESHOLD,
    MAIN_FACTORS,
    N_ITEMS,
    PST_THRESHOLD,
    TOTAL_THRESHOLD,
)


def r0_detail(x) -> dict:
    """单份答卷的 R0 明细，全部用整数运算避免浮点比较分歧。"""
    values = [int(v) for v in x]
    if len(values) != N_ITEMS:
        raise ValueError("x must have exactly 90 entries")
    if any(v < 0 or v > 4 for v in values):
        raise ValueError("x values must lie in 0-4")

    total = sum(values)
    pst = sum(1 for v in values if v > 0)
    factor_sums = {
        name: sum(values[i - 1] for i in FACTOR_ITEMS[name]) for name in MAIN_FACTORS
    }
    factor_sizes = {name: len(FACTOR_ITEMS[name]) for name in MAIN_FACTORS}
    c3 = any(factor_sums[name] >= factor_sizes[name] for name in MAIN_FACTORS)
    c1 = total >= TOTAL_THRESHOLD
    c2 = pst > PST_THRESHOLD
    return {
        "y": int(c1 or c2 or c3),
        "c1": int(c1),
        "c2": int(c2),
        "c3": int(c3),
        "total": int(total),
        "pst": int(pst),
        "max_factor_mean": max(factor_sums[n] / factor_sizes[n] for n in MAIN_FACTORS),
    }


def r0_labels(X) -> np.ndarray:
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.shape[1] != N_ITEMS:
        raise ValueError(f"expected (n, {N_ITEMS}) matrix, got {arr.shape}")
    out = np.empty(arr.shape[0], dtype=np.int64)
    for i in range(arr.shape[0]):
        out[i] = r0_detail(arr[i])["y"]
    return out


def factor_mean_threshold() -> float:
    return float(FACTOR_THRESHOLD)


@dataclass(frozen=True)
class Confusion:
    tp: int
    fn: int
    tn: int
    fp: int

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.tn + self.fp

    def as_dict(self) -> dict:
        return {"tp": self.tp, "fn": self.fn, "tn": self.tn, "fp": self.fp}


def confusion(pred: np.ndarray, label: np.ndarray) -> Confusion:
    pred = np.asarray(pred, dtype=np.int64)
    label = np.asarray(label, dtype=np.int64)
    if pred.shape != label.shape:
        raise ValueError("pred and label must have the same shape")
    tp = int(np.sum((pred == 1) & (label == 1)))
    fn = int(np.sum((pred == 0) & (label == 1)))
    tn = int(np.sum((pred == 0) & (label == 0)))
    fp = int(np.sum((pred == 1) & (label == 0)))
    return Confusion(tp, fn, tn, fp)


def safe_ratio(num: int, den: int) -> float | None:
    """分母为 0 时返回 None（指标记为 NA），绝不把未定义写成 0。"""
    return (num / den) if den else None


def metrics_from_confusion(cf: Confusion) -> dict:
    recall = safe_ratio(cf.tp, cf.tp + cf.fn)
    spec = safe_ratio(cf.tn, cf.tn + cf.fp)
    ppv = safe_ratio(cf.tp, cf.tp + cf.fp)
    npv = safe_ratio(cf.tn, cf.tn + cf.fn)
    if recall is None or spec is None:
        balanced = None
    else:
        balanced = (recall + spec) / 2.0
    return {
        **cf.as_dict(),
        "recall": recall,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "balanced_accuracy": balanced,
    }


def cost_summary(costs: np.ndarray) -> dict:
    costs = np.asarray(costs, dtype=float)
    if costs.size == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None}
    return {
        "n": int(costs.size),
        "mean": float(np.mean(costs)),
        "median": float(np.median(costs)),
        "p90": float(np.percentile(costs, 90)),
        "p95": float(np.percentile(costs, 95)),
        "max": float(np.max(costs)),
    }


__all__ = [
    "Confusion",
    "confusion",
    "cost_summary",
    "metrics_from_confusion",
    "r0_detail",
    "r0_labels",
    "safe_ratio",
]
