"""约束式停止工作点选择：召回/特异下最省题，而不是平均奖励最优。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (
    ASK_COST,
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    STOP_HI_GRID,
    STOP_LO_GRID,
    STOP_MIN_RECALL,
    STOP_MIN_SPECIFICITY,
    STOP_THR_GRID,
)
from .scoring import confusion, metrics_from_confusion
from .stop import StopPolicy


def _terminal(prediction: int, label: int, lambda_fn: float, lambda_fp: float, p_pos: float, p_neg: float) -> float:
    if prediction == 1 and label == 0:
        return -lambda_fp / p_neg
    if prediction == 0 and label == 1:
        return -lambda_fn / p_pos
    return 0.0


@dataclass(frozen=True)
class StopFit:
    method: str
    status: str  # "ok" | "infeasible"
    policy: StopPolicy | None
    inner: dict | None
    grid_size: int
    constraints: dict


def _evaluate(
    probabilities: np.ndarray,
    labels: np.ndarray,
    stop: StopPolicy,
    *,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> dict:
    n_episodes = probabilities.shape[0]
    last = probabilities.shape[1] - 1
    predictions = np.zeros(n_episodes, dtype=np.int64)
    asks = np.zeros(n_episodes, dtype=np.int64)
    rewards = np.zeros(n_episodes, dtype=float)

    for i in range(n_episodes):
        prediction, n = int(probabilities[i, last] >= stop.thr), last
        for step in range(last + 1):
            p = float(probabilities[i, step])
            if step >= stop.max_items:
                prediction, n = int(p >= stop.thr), step
                break
            if step < stop.min_items:
                continue
            if p >= stop.hi:
                prediction, n = 1, step
                break
            if p <= stop.lo:
                prediction, n = 0, step
                break
        predictions[i] = prediction
        asks[i] = n
        rewards[i] = -ASK_COST * n + _terminal(
            prediction, int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg
        )
    table = confusion(predictions, labels)
    metrics = metrics_from_confusion(table)
    return {
        "mean_asks": float(np.mean(asks)),
        "mean_reward": float(np.mean(rewards)),
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }


def select_constrained(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    budget: int,
    method: str = "",
    min_recall: float = STOP_MIN_RECALL,
    min_specificity: float = STOP_MIN_SPECIFICITY,
    min_items: int = 0,
    lambda_fn: float = 1.0,
    lambda_fp: float = 1.0,
    p_pos: float = 0.5,
    p_neg: float = 0.5,
    hi_grid=STOP_HI_GRID,
    lo_grid=STOP_LO_GRID,
    thr_grid=STOP_THR_GRID,
) -> StopFit:
    """在网格上选同时满足召回/特异约束的最省题配置；无解报 infeasible。

    评估全部网格配置但不消耗 ASK 额度：这里只扫描已算好的前缀概率，
    不产生新的揭示。调用方需把选参的揭示数单独记入 `predicted_reveals`。
    """
    probs = np.asarray(probabilities, dtype=float)
    label = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2:
        raise ValueError("probabilities must be 2-D")
    if probs.shape[0] != label.shape[0]:
        raise ValueError("probabilities and labels must have the same rows")
    if probs.shape[1] < 2:
        raise ValueError("probabilities need at least one prefix beyond the empty state")

    feasible: list[tuple[float, float, StopPolicy, dict]] = []
    for hi in hi_grid:
        for lo in lo_grid:
            if lo > hi:
                continue
            for thr in thr_grid:
                stop = StopPolicy(
                    max_items=budget, hi=hi, lo=lo, thr=thr, min_items=min_items
                )
                stats = _evaluate(
                    probs,
                    label,
                    stop,
                    lambda_fn=lambda_fn,
                    lambda_fp=lambda_fp,
                    p_pos=p_pos,
                    p_neg=p_neg,
                )
                if stats["recall"] is None or stats["specificity"] is None:
                    continue
                if stats["recall"] + 1e-12 < min_recall:
                    continue
                if stats["specificity"] + 1e-12 < min_specificity:
                    continue
                feasible.append((stats["mean_asks"], -stats["mean_reward"], stop, stats))

    constraints = {
        "min_recall": float(min_recall),
        "min_specificity": float(min_specificity),
        "min_items": int(min_items),
    }
    grid_size = len(hi_grid) * len(lo_grid) * len(thr_grid)

    if not feasible:
        return StopFit(method, "infeasible", None, None, grid_size, constraints)

    feasible.sort(
        key=lambda item: (
            item[0],
            -item[3]["recall"],
            -item[3]["specificity"],
            item[2].hi,
            item[2].lo,
            item[2].thr,
        )
    )
    asks, neg_reward, policy, stats = feasible[0]
    report = {
        **stats,
        "evaluations": grid_size,
        "feasible_configurations": len(feasible),
    }
    return StopFit(method, "ok", policy, report, grid_size, constraints)


__all__ = ["StopFit", "select_constrained"]
