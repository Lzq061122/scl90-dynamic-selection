"""报告字段与 LR 计数的验收测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p3 import smoke  # noqa: E402
from p3.strong_orders import orders_for_fit_with_stats  # noqa: E402


def _run(asks, predictions, labels, subjects, reasons=None, complete=None):
    n = len(asks)
    return {
        "asks": np.asarray(asks, dtype=np.int64),
        "predictions": np.asarray(predictions, dtype=np.int64),
        "rewards": np.zeros(n),
        "reasons": reasons or {2: n},
        "subjects": np.asarray(subjects, dtype=np.int64),
        "complete": np.ones(n, dtype=bool) if complete is None else np.asarray(complete),
    }


def test_summary_reports_performance_fields():
    run = _run(
        asks=[0, 3, 40, 12],
        predictions=[0, 1, 1, 0],
        labels=np.array([0, 1, 0, 1]),
        subjects=[11, 12, 13, 14],
    )
    out = smoke._summarise("p", run, np.array([0, 1, 0, 1]), budget=40)
    assert out["tp"] == 1 and out["fn"] == 1 and out["tn"] == 1 and out["fp"] == 1
    assert out["n_subjects"] == 4
    assert out["zero_ask_rate"] == pytest.approx(0.25)
    assert out["hit_budget_rate"] == pytest.approx(0.25)
    assert out["median_asks"] == pytest.approx(7.5)
    assert out["p95_asks"] >= out["median_asks"]


def test_summary_counts_repeated_subjects_once():
    run = _run(
        asks=[1, 1],
        predictions=[1, 1],
        labels=np.array([1, 1]),
        subjects=[7, 7],
    )
    out = smoke._summarise("p", run, np.array([1, 1]), budget=40)
    assert out["n_subjects"] == 1
    assert out["n_episodes"] == 2


def test_summary_marks_primary_and_auxiliary_roles():
    run = _run([1, 1], [1, 1], np.array([1, 1]), [1, 2])
    primary = smoke._summarise("fixed_auc", run, np.array([1, 1]), budget=40)
    auxiliary = smoke._summarise("fixed_asc", run, np.array([1, 1]), budget=40)
    assert primary["role"] == "primary"
    assert auxiliary["role"] == "auxiliary"


def test_strong_order_stats_count_logistic_fits():
    rng = np.random.default_rng(0)
    n_items = 20
    X = rng.integers(0, 5, size=(80, n_items))
    y = (X[:, :3].sum(axis=1) >= 6).astype(int)
    orders, stats = orders_for_fit_with_stats(
        X, y, seed=1, greedy_steps=3, n_folds=3, l1_cs=(0.1, 1.0)
    )
    assert set(orders) == {"auc", "l1", "greedy"}
    # L1: 2 个 C × 3 折 + 1 次全量
    assert stats["l1_lr_fits"] == 2 * 3 + 1
    # 贪心: 前 3 步各对剩余题目各拟合一次
    assert stats["greedy_lr_fits"] == n_items + (n_items - 1) + (n_items - 2)
    assert stats["lr_fits"] == stats["l1_lr_fits"] + stats["greedy_lr_fits"]
    assert stats["auc_seconds"] >= 0.0 and stats["greedy_seconds"] >= 0.0
