"""概率校准诊断：Brier、log loss、可靠性分箱与按题数分层。

这些数字只用于开发期检查预测器，不作为方法收益的证据。
"""

from __future__ import annotations

import numpy as np
import pytest

from p3.calibration import brier_score, calibration_report, log_loss, reliability_bins


def test_perfect_predictions_have_zero_brier_and_log_loss():
    p = np.array([0.0, 1.0, 1.0])
    y = np.array([0, 1, 1])
    assert brier_score(p, y) == pytest.approx(0.0)
    assert log_loss(p, y) == pytest.approx(0.0)


def test_constant_prior_has_closed_form_brier():
    prior = 0.4
    y = np.array([0, 1, 0, 1, 0])
    p = np.full(5, prior)
    assert brier_score(p, y) == pytest.approx(prior * (1 - prior))


def test_log_loss_penalises_confident_wrong_answers():
    good = log_loss(np.array([0.9]), np.array([1]))
    bad = log_loss(np.array([0.1]), np.array([1]))
    assert bad > good


def test_reliability_bins_count_and_average():
    p = np.array([0.05, 0.15, 0.55, 0.95])
    y = np.array([0, 1, 1, 1])
    bins = reliability_bins(p, y, n_bins=10)
    assert sum(row["n"] for row in bins) == 4
    occupied = [row for row in bins if row["n"] > 0]
    assert len(occupied) == 4
    assert occupied[0]["mean_predicted"] == pytest.approx(0.05)
    assert occupied[0]["observed_rate"] == pytest.approx(0.0)
    assert occupied[1]["mean_predicted"] == pytest.approx(0.15)
    assert occupied[1]["observed_rate"] == pytest.approx(1.0)


def test_calibration_report_splits_by_question_count():
    records = [
        {"n": 0, "p": 0.5, "y": 1},
        {"n": 0, "p": 0.5, "y": 0},
        {"n": 10, "p": 0.9, "y": 1},
        {"n": 10, "p": 0.9, "y": 0},
    ]
    report = calibration_report(records, n_bins=5)
    assert report["overall"]["n"] == 4
    assert set(report["by_n"]) == {0, 10}
    assert report["by_n"][0]["observed_rate"] == pytest.approx(0.5)
    assert report["by_n"][10]["observed_rate"] == pytest.approx(0.5)
    assert report["overall"]["brier"] == pytest.approx((0.25 + 0.25 + 0.01 + 0.81) / 4)


def test_calibration_report_marginal_baseline_uses_overall_rate():
    records = [{"n": 3, "p": 0.2, "y": 1}] * 4
    report = calibration_report(records, n_bins=5)
    prior = report["overall"]["observed_rate"]
    assert report["marginal"]["brier"] == pytest.approx(prior * (1 - prior))


def test_empty_records_are_reported_as_empty():
    report = calibration_report([], n_bins=5)
    assert report["overall"]["n"] == 0
    assert report["by_n"] == {}
