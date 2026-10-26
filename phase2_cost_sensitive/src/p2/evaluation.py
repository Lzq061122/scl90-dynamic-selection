"""成本—性能评价：轨迹回放、停止参数扫描、约束式选择。"""

from __future__ import annotations

import numpy as np

from scl90ml.metrics import binary_metrics, item_stats

from .config import BUDGET_GRID, HI_GRID, LO_GRID
from .stopping_policy import StoppingRule


def dynamic_trajectory(model, selector, X: np.ndarray, max_steps: int = 30):
    """按“无提前停止”的方式走满 max_steps，记录每步的概率与题目。

    停止阈值不影响后续路径（策略只看答案与模型），因此一次轨迹可复用于所有
    停止参数的离线扫描；测试集上仍会用真实回放抽查一致性。
    """
    n = len(X)
    PS = np.zeros((n, max_steps + 1))
    items = []
    for i in range(n):
        row = np.asarray(X[i])
        answers: dict[int, int] = {}
        path: list[int] = []
        best, p = selector.select_with_prob(model, answers)
        PS[i, 0] = p
        for step in range(max_steps):
            if best is None:
                break
            answers[int(best)] = int(row[int(best)])
            path.append(int(best) + 1)
            best, p = selector.select_with_prob(model, answers)
            PS[i, step + 1] = p
        items.append(path)
    return PS, items


def fixed_trajectory(model, order: list[int], X: np.ndarray, max_steps: int = 30) -> np.ndarray:
    """固定题序下每答完 k 题的概率序列；路径固定，与停止规则无关。"""
    n = len(X)
    PS = np.zeros((n, max_steps + 1))
    Z = np.full((n, X.shape[1]), np.nan)
    PS[:, 0] = model.predict_masked(Z)
    for k in range(max_steps):
        j = int(order[k]) - 1
        Z[:, j] = X[:, j]
        PS[:, k + 1] = model.predict_masked(Z)
    return PS


def apply_stop(
    PS: np.ndarray,
    rule: StoppingRule,
    thr: float = 0.5,
    max_items: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """把停止规则套到已有概率轨迹上，返回 (成本, 预测)。"""
    n, k_total = PS.shape
    k_total -= 1
    limit = min(rule.max_items if max_items is None else max_items, k_total)
    if rule.mode == "dynamic":
        hit = (PS >= rule.hi) | (PS <= rule.lo)
        if rule.min_items:
            hit[:, : rule.min_items] = False
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), k_total)
        cost = np.minimum(first, limit)
    else:
        cost = np.full(n, limit, dtype=int)
    pred = (PS[np.arange(n), cost] >= thr).astype(int)
    return cost, pred


def summarize(y: np.ndarray, pred: np.ndarray, cost: np.ndarray) -> dict:
    m = binary_metrics(y, pred)
    stats = item_stats(cost)
    m.update({f"cost_{k}": v for k, v in stats.items() if k not in ("n",)})
    m["cost_mean"] = float(np.mean(cost))
    m["cost_pos_mean"] = float(np.mean(cost[y == 1])) if np.any(y == 1) else float("nan")
    m["cost_neg_mean"] = float(np.mean(cost[y == 0])) if np.any(y == 0) else float("nan")
    m["pred_positive"] = int(np.sum(pred == 1))
    m["n"] = int(len(y))
    return m


def sweep_stop(
    PS: np.ndarray,
    y: np.ndarray,
    item_cap: int,
    thrs=(0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
    budgets=BUDGET_GRID,
    min_items_grid=(0,),
):
    """在验证集上枚举 (hi, lo, thr, max_items, min_items)，产出所有可行点。"""
    rows = []
    for max_items in budgets:
        if max_items > item_cap:
            continue
        for hi in HI_GRID:
            for lo in LO_GRID:
                if lo >= hi:
                    continue
                for min_items in min_items_grid:
                    if min_items > max_items:
                        continue
                    rule = StoppingRule(
                        "dynamic", max_items, hi=hi, lo=lo, min_items=min_items
                    )
                    cost, _ = apply_stop(PS, rule)
                    for thr in thrs:
                        pred = (PS[np.arange(len(y)), cost] >= thr).astype(int)
                        m = binary_metrics(y, pred)
                        rows.append(
                            {
                                "hi": hi,
                                "lo": lo,
                                "thr": thr,
                                "max_items": max_items,
                                "min_items": min_items,
                                "cost_mean": float(cost.mean()),
                                "recall": m["sensitivity"],
                                "specificity": m["specificity"],
                                "balanced_accuracy": m["balanced_accuracy"],
                            }
                        )
    return rows


def select_constrained(rows: list[dict], recall_target: float, spec_floor: float) -> dict | None:
    """满足 recall 与 spec 约束的平均题量最小配置；无解返回 None。"""
    feasible = [
        r
        for r in rows
        if r["recall"] >= recall_target - 1e-9 and r["specificity"] >= spec_floor - 1e-9
    ]
    if not feasible:
        return None
    feasible.sort(key=lambda r: (r["cost_mean"], -r["recall"], -r["specificity"]))
    return feasible[0]


def sweep_fixed_k(
    PS: np.ndarray,
    y: np.ndarray,
    ks,
    thrs=(0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
):
    rows = []
    n = len(y)
    for k in ks:
        if k >= PS.shape[1]:
            continue
        for thr in thrs:
            pred = (PS[:, k] >= thr).astype(int)
            m = binary_metrics(y, pred)
            rows.append(
                {
                    "k": k,
                    "thr": thr,
                    "cost_mean": float(k),
                    "recall": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                }
            )
    return rows
