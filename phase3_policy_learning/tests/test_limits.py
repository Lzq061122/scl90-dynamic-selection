"""资源上限的硬边界与退出原因（阻断一回归用例）。

反例来源：`REVIEW_21b3e64_LIMIT_PROBE.json`——`max_asks=1` 却报 `asks_used=220`，
且 0.007 秒被标成 `stopped_by="wall"`。
"""

from __future__ import annotations

import numpy as np

from p3.constants import N_ITEMS
from p3.smoke import run_smoke


def synthetic(n_rows: int = 400, seed: int = 5):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n_rows, N_ITEMS))
    score = (X[:, :6] >= 3).sum(axis=1)
    y = (score >= 3).astype(np.int64)
    return X, y


def tiny_kwargs(**overrides):
    base = dict(
        seed=3,
        max_subjects=4,
        max_episodes=200,
        max_asks=4000,
        wall_seconds=300.0,
        budget=6,
        model_params={"max_iter": 10},
        min_recall=0.5,
        min_specificity=0.5,
    )
    base.update(overrides)
    return base


def exercised_episodes(report) -> int:
    return sum(int(row["n_episodes"]) for row in report["results"])


def exercised_asks(report) -> int:
    return sum(
        int(row["total_asks"]) for row in report["results"] if row["policy"] != "all_ask_r0"
    )


def test_ask_limit_is_hard_and_reported_as_asks():
    X, y = synthetic()
    report = run_smoke(X, y, **tiny_kwargs(max_subjects=8, max_episodes=400, max_asks=1))
    limits = report["limits"]
    assert limits["asks_used"] <= 1
    assert limits["stopped_by"] == "asks"
    assert limits["complete"] is False
    assert exercised_episodes(report) <= 1
    assert limits["skipped_policies"]


def test_episode_limit_caps_executed_episodes():
    X, y = synthetic()
    report = run_smoke(X, y, **tiny_kwargs(max_episodes=1, max_asks=100000))
    limits = report["limits"]
    assert limits["episodes_used"] == 1
    assert limits["stopped_by"] == "episodes"
    assert limits["complete"] is False
    assert exercised_episodes(report) == 1


def test_wall_clock_reason_is_separate_from_ask_exhaustion():
    X, y = synthetic()

    def fast_clock():
        return fast_clock.now

    fast_clock.now = 0.0

    def ticking():
        fast_clock.now += 10.0
        return fast_clock.now

    report = run_smoke(X, y, **tiny_kwargs(wall_seconds=1.0, clock=ticking))
    assert report["limits"]["stopped_by"] == "wall"
    assert report["limits"]["complete"] is False


def test_completed_run_accounts_every_revealed_item():
    X, y = synthetic()
    report = run_smoke(X, y, **tiny_kwargs())
    limits = report["limits"]
    assert limits["stopped_by"] == "completed"
    assert limits["complete"] is True
    assert limits["asks_used"] == exercised_asks(report)
    assert limits["reference_asks_theoretical"] == 90 * limits["subjects_sampled"]
    assert limits["reference_rows_used"] <= limits["subjects_sampled"]
    assert limits["reference_asks_counted"] is False
    assert exercised_asks(report) <= limits["max_asks"]
    assert exercised_episodes(report) <= limits["max_episodes"]
    assert limits["subjects_used"] <= limits["max_subjects"]
