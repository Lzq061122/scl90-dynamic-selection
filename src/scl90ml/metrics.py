"""评价指标。"""

from __future__ import annotations

import math

import numpy as np

Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def binary_metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None = None) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    n = len(y)
    pos = tp + fn
    neg = tn + fp

    sens = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    acc = (tp + tn) / n if n else float("nan")
    bal = (sens + spec) / 2 if pos and neg else float("nan")

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0

    auroc = float("nan")
    if proba is not None and pos and neg:
        from sklearn.metrics import roc_auc_score

        auroc = float(roc_auc_score(y, proba))

    brier = float("nan")
    if proba is not None:
        brier = float(np.mean((np.asarray(proba) - y) ** 2))

    acc_lo, acc_hi = wilson_ci(tp + tn, n)
    sens_lo, sens_hi = wilson_ci(tp, pos)
    spec_lo, spec_hi = wilson_ci(tn, neg)

    return {
        "n": n,
        "positives": pos,
        "negatives": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "balanced_accuracy": bal,
        "mcc": mcc,
        "auroc": auroc,
        "brier": brier,
        "accuracy_ci_low": acc_lo,
        "accuracy_ci_high": acc_hi,
        "sensitivity_ci_low": sens_lo,
        "sensitivity_ci_high": sens_hi,
        "specificity_ci_low": spec_lo,
        "specificity_ci_high": spec_hi,
    }


def item_stats(costs: np.ndarray) -> dict:
    costs = np.asarray(costs, dtype=float)
    return {
        "items_mean": float(costs.mean()),
        "items_sd": float(costs.std(ddof=1)) if len(costs) > 1 else 0.0,
        "items_median": float(np.median(costs)),
        "items_p90": float(np.percentile(costs, 90)),
        "items_p95": float(np.percentile(costs, 95)),
        "items_min": float(costs.min()),
        "items_max": float(costs.max()),
    }


def threshold_sweep(y: np.ndarray, proba: np.ndarray, thresholds) -> list[dict]:
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba)
    out = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        m = binary_metrics(y, pred)
        out.append(
            {
                "threshold": float(t),
                "accuracy": m["accuracy"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "balanced_accuracy": m["balanced_accuracy"],
            }
        )
    return out
