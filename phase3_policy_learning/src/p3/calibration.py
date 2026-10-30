"""概率校准诊断：Brier、log loss、可靠性分箱与按题数分层。

这些数字只用于开发期检查预测器，不作为方法收益的证据。
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _as_arrays(p, y):
    prob = np.asarray(p, dtype=float).ravel()
    label = np.asarray(y, dtype=float).ravel()
    if prob.shape != label.shape:
        raise ValueError("p and y must have the same length")
    if prob.size and not np.all((prob >= 0.0) & (prob <= 1.0)):
        raise ValueError("p must lie in [0, 1]")
    return prob, label


def brier_score(p, y) -> float:
    prob, label = _as_arrays(p, y)
    if prob.size == 0:
        raise ValueError("empty input")
    return float(np.mean((prob - label) ** 2))


def log_loss(p, y) -> float:
    prob, label = _as_arrays(p, y)
    if prob.size == 0:
        raise ValueError("empty input")
    clipped = np.clip(prob, EPS, 1.0 - EPS)
    return float(-np.mean(label * np.log(clipped) + (1.0 - label) * np.log(1.0 - clipped)))


def reliability_bins(p, y, *, n_bins: int = 10) -> list[dict]:
    """等宽可靠性分箱；上边界归入最后一箱。"""
    prob, label = _as_arrays(p, y)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        picked = index == b
        count = int(picked.sum())
        rows.append(
            {
                "bin": b,
                "left": float(edges[b]),
                "right": float(edges[b + 1]),
                "n": count,
                "mean_predicted": float(prob[picked].mean()) if count else None,
                "observed_rate": float(label[picked].mean()) if count else None,
            }
        )
    return rows


def _summary(prob: np.ndarray, label: np.ndarray, *, n_bins: int) -> dict:
    if prob.size == 0:
        return {
            "n": 0,
            "observed_rate": None,
            "mean_predicted": None,
            "brier": None,
            "log_loss": None,
            "bins": [],
        }
    return {
        "n": int(prob.size),
        "observed_rate": float(label.mean()),
        "mean_predicted": float(prob.mean()),
        "brier": brier_score(prob, label),
        "log_loss": log_loss(prob, label),
        "bins": reliability_bins(prob, label, n_bins=n_bins),
    }


def calibration_report(records, *, n_bins: int = 10) -> dict:
    """按题数分层汇总校准诊断。

    `records` 每项形如 `{"n": 已答题数, "p": 概率, "y": 真实标签}`。
    `marginal` 是用整体观测阳性率作常数预测的基线。
    """
    rows = list(records)
    if not rows:
        return {"overall": _summary(np.zeros(0), np.zeros(0), n_bins=n_bins), "by_n": {}, "marginal": {"n": 0}}

    prob = np.array([float(row["p"]) for row in rows], dtype=float)
    label = np.array([float(row["y"]) for row in rows], dtype=float)
    counts = np.array([int(row["n"]) for row in rows], dtype=int)

    by_n: dict[int, dict] = {}
    for n_value in sorted(set(int(v) for v in counts)):
        picked = counts == n_value
        by_n[n_value] = _summary(prob[picked], label[picked], n_bins=n_bins)

    overall = _summary(prob, label, n_bins=n_bins)
    prior = float(label.mean())
    marginal = {
        "n": int(label.size),
        "observed_rate": prior,
        "brier": float(np.mean((prior - label) ** 2)),
        "log_loss": log_loss(np.full(label.size, prior), label),
    }
    return {"overall": overall, "by_n": by_n, "marginal": marginal}
