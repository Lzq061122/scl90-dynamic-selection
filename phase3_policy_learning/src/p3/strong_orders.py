"""强固定题序适配：AUC / L1 / 固定 Greedy，只允许读取 fit 分区。

算法全部来自 `p22.orders`（只读复用，不改历史模块），这里只做三件事：

1. 把 fit 分区整块交给 p22，外层 inner/val/test 一律不参与；
2. 统一返回 1-based、覆盖 1..n 的唯一题序，并校验无缺号；
3. 给出一份可缓存的指纹（数据/行号/种子/算法参数）。

题序生成需要的 LR / CV 计算量与共同预测器的 fit 不是同一件事，
真实执行时必须单独计数（见 README 的资源估算）。
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import p22.orders as p22_orders

from p22.orders import (
    greedy_order_inner,
    group_folds,
    group_holdout_mask,
    l1_order_train_cv,
)
from p22.config import GREEDY_INNER_VAL_FRAC, L1_CS, MAX_STEPS, N_FOLDS
from scl90ml.baselines import rank_items_by_auc

from .split import pattern_group_ids


ALGORITHM_VERSION = "p22.orders/auc+l1+greedy/1"


class OrderUnavailable(RuntimeError):
    """某条强题序在 fit 分区上无法生成（如折内只有单一类别）。"""


def _l1_is_feasible(y, groups, n_folds: int, seed: int) -> bool:
    """L1 的每折训练/验证两侧都必须含两类，否则该序不成立。"""
    folds = group_folds(np.asarray(groups), int(n_folds), int(seed))
    for fold in range(int(n_folds)):
        train = folds != fold
        if len(np.unique(np.asarray(y)[train])) < 2:
            return False
        if len(np.unique(np.asarray(y)[~train])) < 2:
            return False
    return True


def _check_block(X, y) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X)
    y = np.asarray(y).astype(np.int64)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D matrix")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    if X.shape[0] < 2:
        raise ValueError("fit block must contain at least two rows")
    if len(np.unique(y)) < 2:
        raise ValueError("fit block must contain both classes")
    return X, y


def _validate_order(order, n_items: int, name: str) -> tuple[int, ...]:
    order = tuple(int(item) for item in order)
    if len(order) != n_items:
        raise ValueError(f"{name} order must cover {n_items} items")
    if set(order) != set(range(1, n_items + 1)):
        raise ValueError(f"{name} order must be a permutation of 1..{n_items}")
    return order


def _greedy_is_feasible(y, groups, seed: int, val_frac: float) -> bool:
    """贪心的 inner 划分两侧都必须含两类，否则前向选择无法拟合。"""
    in_val = group_holdout_mask(np.asarray(groups), np.asarray(y), int(seed), float(val_frac))
    if in_val.all() or not in_val.any():
        return False
    if len(np.unique(np.asarray(y)[~in_val])) < 2:
        return False
    return len(np.unique(np.asarray(y)[in_val])) >= 2


class _FitCounter:
    """统计某段代码里 `LogisticRegression.fit` 被调用的次数。"""

    def __init__(self):
        self.count = 0


@contextmanager
def _count_lr_fits():
    """局部替换 `p22.orders` 里的 LR 名称，只计数，不改算法参数。

    `p22.orders` 通过模块级名称调用 `LogisticRegression`，因此替换模块属性即可；
    上下文结束后原对象恢复，`p22` 源码本身不被修改。
    """
    counter = _FitCounter()
    original = p22_orders.LogisticRegression

    class _CountingLR(original):  # type: ignore[misc, valid-type]
        def fit(self, *args, **kwargs):
            counter.count += 1
            return super().fit(*args, **kwargs)

    _CountingLR.__name__ = getattr(original, "__name__", "LogisticRegression")
    p22_orders.LogisticRegression = _CountingLR
    try:
        yield counter
    finally:
        p22_orders.LogisticRegression = original


def orders_for_fit_with_stats(
    X_fit,
    y_fit,
    *,
    seed: int,
    groups=None,
    greedy_steps: int = MAX_STEPS,
    l1_cs: tuple[float, ...] = L1_CS,
    n_folds: int = N_FOLDS,
    val_frac: float = GREEDY_INNER_VAL_FRAC,
    skip_unavailable: bool = False,
) -> tuple[dict[str, tuple[int, ...]], dict]:
    """同 `orders_for_fit`，额外返回 LR 拟合次数与三条序各自的耗时。"""
    stats: dict = {}
    orders = orders_for_fit(
        X_fit,
        y_fit,
        seed=seed,
        groups=groups,
        greedy_steps=greedy_steps,
        l1_cs=l1_cs,
        n_folds=n_folds,
        val_frac=val_frac,
        skip_unavailable=skip_unavailable,
        stats=stats,
    )
    return orders, stats


def orders_for_fit(
    X_fit,
    y_fit,
    *,
    seed: int,
    groups=None,
    greedy_steps: int = MAX_STEPS,
    l1_cs: tuple[float, ...] = L1_CS,
    n_folds: int = N_FOLDS,
    val_frac: float = GREEDY_INNER_VAL_FRAC,
    skip_unavailable: bool = False,
    stats: dict | None = None,
) -> dict[str, tuple[int, ...]]:
    """在 fit 分区上生成三条强固定题序，返回 1-based 全排列。

    ``skip_unavailable=True`` 时，缺少可行折的算法（如 L1 的某折只有单一类别）
    会被省略而不是抛错，由调用方登记为不可用；默认仍抛 ``OrderUnavailable``，
    避免静默丢掉已声明的基线。
    """
    X, y = _check_block(X_fit, y_fit)
    if groups is None:
        groups = pattern_group_ids(X)
    groups = np.asarray(groups)
    if groups.shape[0] != X.shape[0]:
        raise ValueError("groups must align with fit rows")

    n_items = int(X.shape[1])
    l1 = greedy = None
    started = time.perf_counter()
    auc = rank_items_by_auc(X, y)
    auc_seconds = time.perf_counter() - started
    l1_counter = _FitCounter()
    l1_seconds = 0.0
    if _l1_is_feasible(y, groups, int(n_folds), int(seed)):
        with _count_lr_fits() as l1_counter:
            started = time.perf_counter()
            l1, _, _ = l1_order_train_cv(
                X, y, groups, seed, cs=tuple(l1_cs), n_folds=int(n_folds)
            )
            l1_seconds = time.perf_counter() - started
    elif not skip_unavailable:
        raise OrderUnavailable("l1: a fold contains a single class")
    l1_fits = l1_counter.count

    greedy_counter = _FitCounter()
    greedy_seconds = 0.0
    if _greedy_is_feasible(y, groups, int(seed), float(val_frac)):
        with _count_lr_fits() as greedy_counter:
            started = time.perf_counter()
            greedy, _ = greedy_order_inner(
                X,
                y,
                groups,
                seed,
                auc_fallback=auc,
                k_max=int(greedy_steps),
                val_frac=float(val_frac),
            )
            greedy_seconds = time.perf_counter() - started
    elif skip_unavailable:
        greedy_counter.count = 0
        greedy_seconds = 0.0
    else:
        raise OrderUnavailable("greedy: the inner split contains a single class")
    greedy_fits = greedy_counter.count
    if stats is not None:
        greedy_bound = sum(
            max(n_items - step, 0) for step in range(min(int(greedy_steps), n_items))
        )
        l1_bound = len(tuple(l1_cs)) * int(n_folds) + 1 if l1 is not None else 0
        stats.update(
            {
                "n_items": n_items,
                "greedy_steps": int(greedy_steps),
                "l1_cs": list(tuple(l1_cs)),
                "n_folds": int(n_folds),
                "auc_seconds": round(auc_seconds, 4),
                "l1_seconds": round(l1_seconds, 4),
                "greedy_seconds": round(greedy_seconds, 4),
                "l1_lr_fits": l1_fits,
                "greedy_lr_fits": greedy_fits,
                "lr_fits": l1_fits + greedy_fits,
                "lr_fits_upper_bound": l1_bound + greedy_bound,
                "lr_fits_counted_not_estimated": True,
            }
        )
    orders = {
        "auc": _validate_order(auc, n_items, "auc"),
        "l1": None if l1 is None else _validate_order(l1, n_items, "l1"),
        "greedy": None if greedy is None else _validate_order(greedy, n_items, "greedy"),
    }
    return {key: order for key, order in orders.items() if order is not None}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_sha256() -> dict[str, str]:
    """记录题序来源的代码指纹：p22 算法与 p3 薄适配各自一份。"""
    repo = Path(__file__).resolve().parents[3]
    p22 = repo / "phase2_2_fair_baseline" / "src" / "p22"
    p22_digest = hashlib.sha256()
    for name in ("orders.py", "config.py"):
        p22_digest.update(_file_sha256(p22 / name).encode("ascii"))
    return {
        "p22_source_sha256": p22_digest.hexdigest(),
        "p3_source_sha256": _file_sha256(Path(__file__).resolve()),
    }


def orders_fingerprint_detail(
    X_fit,
    y_fit,
    *,
    seed: int,
    greedy_steps: int = MAX_STEPS,
    l1_cs: tuple[float, ...] = L1_CS,
    n_folds: int = N_FOLDS,
    fit_index=None,
) -> dict:
    """题序缓存的完整指纹明细；`orders_fingerprint` 只返回它的 sha256。"""
    X, y = _check_block(X_fit, y_fit)
    payload = {
        "algorithm": ALGORITHM_VERSION,
        "n_rows": int(X.shape[0]),
        "n_items": int(X.shape[1]),
        "seed": int(seed),
        "greedy_steps": int(greedy_steps),
        "l1_cs": [float(c) for c in l1_cs],
        "n_folds": int(n_folds),
        "val_frac": float(GREEDY_INNER_VAL_FRAC),
        "n_pos": int(np.sum(y == 1)),
        "fit_rows": int(X.shape[0]),
        "fit_content_sha256": hashlib.sha256(
            np.ascontiguousarray(X, dtype=np.int64).tobytes()
            + np.ascontiguousarray(y, dtype=np.int64).tobytes()
        ).hexdigest(),
    }
    payload.update(_source_sha256())
    if fit_index is not None:
        index = np.asarray(fit_index, dtype=np.int64).ravel()
        if index.shape[0] != X.shape[0]:
            raise ValueError("fit_index must align with fit rows")
        payload["fit_index_sha256"] = hashlib.sha256(
            np.ascontiguousarray(index).tobytes()
        ).hexdigest()
        payload["fit_index_min"] = int(index.min())
        payload["fit_index_max"] = int(index.max())
    return payload


def orders_fingerprint(
    X_fit,
    y_fit,
    *,
    seed: int,
    greedy_steps: int = MAX_STEPS,
    l1_cs: tuple[float, ...] = L1_CS,
    n_folds: int = N_FOLDS,
    fit_index=None,
) -> str:
    """题序缓存的指纹：数据内容 + fit 行号 + 来源代码 + 算法参数。"""
    detail = orders_fingerprint_detail(
        X_fit,
        y_fit,
        seed=seed,
        greedy_steps=greedy_steps,
        l1_cs=l1_cs,
        n_folds=n_folds,
        fit_index=fit_index,
    )
    return hashlib.sha256(json.dumps(detail, sort_keys=True).encode("utf-8")).hexdigest()


__all__ = [
    "ALGORITHM_VERSION",
    "OrderUnavailable",
    "orders_for_fit",
    "orders_for_fit_with_stats",
    "orders_fingerprint",
    "orders_fingerprint_detail",
]
