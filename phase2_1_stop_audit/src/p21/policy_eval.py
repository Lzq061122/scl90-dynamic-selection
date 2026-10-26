"""四种停止策略的网格评估与选参。

与 Phase 2 的 ``sweep_stop`` 的区别：

* 停止语义来自 :mod:`p21.stop_semantics`，早停标签由触发分支决定。
* 每个 mode 只枚举它真正使用的参数：S0 无早停，S1 只枚举 hi，S2 只枚举 lo。
  这不是"用阈值模拟关闭"，而是根本不生成对应的候选配置。
"""

from __future__ import annotations

import numpy as np

from .stop_semantics import REASON_EARLY_NEGATIVE, REASON_EARLY_POSITIVE, StopRule, apply_stop

from scl90ml.metrics import binary_metrics


def mode_grid(mode: str, hi_grid, lo_grid, thrs) -> list[tuple[float, float, float]]:
    """返回该 mode 下需要枚举的 (hi, lo, thr) 组合。"""
    if mode == "S0":
        return [(2.0, -1.0, thr) for thr in thrs]
    if mode == "S1":
        return [(hi, -1.0, thr) for hi in hi_grid for thr in thrs]
    if mode == "S2":
        return [(2.0, lo, thr) for lo in lo_grid for thr in thrs]
    if mode == "S3":
        return [
            (hi, lo, thr)
            for hi in hi_grid
            for lo in lo_grid
            if lo < hi
            for thr in thrs
        ]
    raise ValueError(f"unknown mode {mode!r}")


def sweep_policy(PS, y, mode: str, budgets, hi_grid, lo_grid, thrs) -> list[dict]:
    rows: list[dict] = []
    n = len(y)
    idx = np.arange(n)
    combos = mode_grid(mode, hi_grid, lo_grid, thrs)
    for max_items in budgets:
        if max_items > PS.shape[1] - 1:
            continue
        for hi, lo, thr in combos:
            rule = StopRule(mode, max_items, hi=hi, lo=lo, thr=thr)
            cost, pred, reason = apply_stop(PS, rule)
            m = binary_metrics(y, pred)
            rows.append(
                {
                    "mode": mode,
                    "hi": hi,
                    "lo": lo,
                    "thr": thr,
                    "max_items": int(max_items),
                    "cost_mean": float(cost.mean()),
                    "recall": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "early_pos_rate": float((reason == REASON_EARLY_POSITIVE).mean()),
                    "early_neg_rate": float((reason == REASON_EARLY_NEGATIVE).mean()),
                    "zero_item_rate": float((cost == 0).mean()),
                }
            )
    return rows


def select_constrained(rows: list[dict], recall_target: float, spec_floor: float) -> dict | None:
    feasible = [
        r
        for r in rows
        if r["recall"] >= recall_target - 1e-9 and r["specificity"] >= spec_floor - 1e-9
    ]
    if not feasible:
        return None
    feasible.sort(key=lambda r: (r["cost_mean"], -r["recall"], -r["specificity"]))
    return feasible[0]


def evaluate_policy(PS, y, cfg) -> dict:
    rule = StopRule(
        cfg["mode"],
        int(cfg["max_items"]),
        hi=float(cfg["hi"]),
        lo=float(cfg["lo"]),
        thr=float(cfg["thr"]),
    )
    cost, pred, reason = apply_stop(PS, rule)
    m = binary_metrics(y, pred)
    return {
        "cost_mean": float(cost.mean()),
        "cost_median": float(np.median(cost)),
        "cost_p90": float(np.quantile(cost, 0.90)),
        "recall": m["sensitivity"],
        "specificity": m["specificity"],
        "balanced_accuracy": m["balanced_accuracy"],
        "early_pos_rate": float((reason == REASON_EARLY_POSITIVE).mean()),
        "early_neg_rate": float((reason == REASON_EARLY_NEGATIVE).mean()),
        "zero_item_rate": float((cost == 0).mean()),
    }


def classify_target(val_best: dict | None, test_m: dict | None, target: float, spec_floor: float):
    """P2 要求的四类情形，不允许统一归为"方法失败"。"""
    if val_best is None:
        return "val_infeasible"
    if test_m is None:
        return "test_missing"
    meets = test_m["recall"] >= target - 1e-9 and test_m["specificity"] >= spec_floor - 1e-9
    if not meets:
        return "test_below_target"
    return "test_meets"
