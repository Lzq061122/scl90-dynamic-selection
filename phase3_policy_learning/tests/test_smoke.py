"""烟测编排：结构、确定性、上限与分区纪律。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.constants import N_ITEMS
from p3.model import HistGradientModel
from p3.smoke import _prefix_probabilities, run_smoke
from p3.state import empty_state


def synthetic(n_rows: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n_rows, N_ITEMS))
    score = (X[:, :6] >= 3).sum(axis=1)
    y = (score >= 3).astype(np.int64)
    return X, y


def smoke_kwargs(**overrides):
    base = dict(
        seed=3,
        max_subjects=24,
        max_episodes=400,
        max_asks=50000,
        wall_seconds=300.0,
        budget=12,
        model_params={"max_iter": 30},
        min_recall=0.5,
        min_specificity=0.5,
        greedy_steps=3,
    )
    base.update(overrides)
    return base


@pytest.fixture(scope="module")
def report():
    X, y = synthetic()
    return run_smoke(X, y, **smoke_kwargs())


def test_report_shape_and_no_test_partition(report):
    assert report["test_partition_used"] is False
    assert report["split"]["outer_test"] == "not_used"
    assert report["split"]["fit"] > 0
    assert report["split"]["inner_val"] > 0
    assert report["split"]["outer_val"] > 0


def test_all_policies_are_reported(report):
    names = {row["policy"] for row in report["results"]}
    expected = {
        "fixed_asc",
        "fixed_balanced",
        "fixedK_10",
        "eig",
        "dynamic_greedy",
        "all_positive",
        "all_negative",
        "all_ask_r0",
    }
    assert expected <= names
    # 倒序序前 12 题全是噪声题：约束下无可行工作点时应如实登记，不得伪造结果。
    skipped = set(report["limits"]["skipped_policies"])
    assert "fixed_desc" in names or "fixed_desc" in skipped


def test_stop_selection_comes_from_inner_val(report):
    info = report["stop_selection"]
    assert info["grid_size"] == 80
    shared = info["shared"]["policy"]
    assert 0.0 <= shared["lo"] <= shared["hi"] <= 1.0
    assert 0.0 <= shared["thr"] <= 1.0
    assert shared["max_items"] == 12
    assert set(info["per_method"]) == {
        "fixed_asc",
        "fixed_balanced",
        "fixed_desc",
        "fixed_auc",
        "fixed_l1",
        "fixed_greedy",
        "eig",
        "dynamic_greedy",
    }
    assert info["constraints"] == {"min_recall": 0.5, "min_specificity": 0.5}


def test_prefix_probability_at_zero_items_equals_empty_state():
    X, y = synthetic(n_rows=400, seed=11)
    model = HistGradientModel.fit(X, y, seed=7, max_iter=30)
    probs = _prefix_probabilities(model, X[:20], tuple(range(1, 91)), 5)
    expected = model.probability(empty_state())
    np.testing.assert_allclose(probs[:, 0], np.full(20, expected))


def test_report_records_empty_state_diagnostics(report):
    diag = report["diagnostics"]
    assert 0.0 <= diag["empty_state_probability"] <= 1.0
    assert 0.0 < diag["train_prior"] < 1.0
    assert isinstance(diag["zero_ask_policies"], list)


def test_min_items_sensitivity_is_reported(report):
    sens = report["stop_selection"]["sensitivity_min_items"]
    assert sens["min_items"] == 1
    assert sens["status"] in {"ok", "infeasible"}
    if sens["status"] == "ok":
        assert sens["policy"]["min_items"] == 1
        assert sens["inner"]["mean_asks"] >= 1.0


def test_confusion_baselines_use_label_conditional_reward(report):
    by_policy = {row["policy"]: row for row in report["results"]}
    config = report["config"]
    prevalence = report["split"]["eval_prevalence"]
    assert by_policy["all_negative"]["mean_reward"] == pytest.approx(
        -prevalence * config["lambda_fn"] / config["p_pos"]
    )
    assert by_policy["all_positive"]["mean_reward"] == pytest.approx(
        -(1.0 - prevalence) * config["lambda_fp"] / config["p_neg"]
    )





def test_limits_are_respected(report):
    limits = report["limits"]
    assert limits["asks_used"] >= 0
    assert limits["episodes_used"] <= 400
    assert limits["stopped_by"] in {"completed", "wall", "asks", "episodes"}
    assert limits["complete"] is (limits["stopped_by"] == "completed")


def test_mean_asks_never_exceed_budget_for_adaptive_policies(report):
    for row in report["results"]:
        if row["policy"] in {"fixed_asc", "eig", "dynamic_greedy", "fixed_balanced", "fixed_desc"}:
            assert row["mean_asks"] <= 12 + 1e-9
        if row["policy"] == "all_ask_r0":
            assert row["mean_asks"] == 90


def test_smoke_is_deterministic():
    X, y = synthetic(seed=4)
    a = run_smoke(X, y, **smoke_kwargs())
    b = run_smoke(X, y, **smoke_kwargs())
    assert [r["mean_reward"] for r in a["results"]] == [r["mean_reward"] for r in b["results"]]
    assert a["stop_selection"] == b["stop_selection"]


def test_max_subjects_caps_evaluation_rows():
    X, y = synthetic(seed=5)
    report = run_smoke(X, y, **smoke_kwargs(max_subjects=10, max_episodes=10))
    assert report["split"]["outer_val_used"] <= 10
    for row in report["results"]:
        assert row["n_episodes"] <= 10


def test_budget_shrinks_when_larger_than_item_count():
    X, y = synthetic(seed=6, n_rows=400)
    report = run_smoke(X, y, **smoke_kwargs(budget=200, max_subjects=10, max_episodes=10))
    assert report["config"]["budget"] == 90


def test_report_records_the_strong_order_fingerprint(report):
    config = report["config"]
    assert len(config["order_fingerprint"]) == 64
    assert config["greedy_steps"] == 3
    assert report["limits"]["order_generation_seconds"] >= 0.0


def test_strong_orders_replay_with_the_shared_stop_and_budget(report):
    names = {row["policy"] for row in report["results"]}
    for label in ("fixed_auc", "fixed_l1", "fixed_greedy"):
        if label in names:
            row = next(r for r in report["results"] if r["policy"] == label)
            assert row["mean_asks"] <= 12 + 1e-9
    assert "order_unavailable" not in report["limits"]["skipped_policies"]


def test_unavailable_strong_orders_are_registered_not_crashed():
    X, y = synthetic(seed=7)
    report = run_smoke(X, y, **smoke_kwargs(strong_orders={}, max_subjects=8, max_episodes=8))
    names = {row["policy"] for row in report["results"]}
    assert not {"fixed_auc", "fixed_l1", "fixed_greedy"} & names
    assert {"fixed_auc", "fixed_l1", "fixed_greedy"} <= set(report["limits"]["skipped_policies"])
