"""轨迹层的等价性测试：F 必须是 D 在「无早停」时的特例。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

P22_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = P22_ROOT.parent
sys.path.insert(0, str(P22_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO_ROOT / "phase2_1_stop_audit" / "src"))


def _engine(n=90, seed=3):
    from p2.evaluation import dynamic_trajectory, fixed_trajectory
    from p2.partial_response_model import PartialResponseModel
    from p2.question_selector import AssociationTables, ExpectedInfoGainSelector

    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n, 90)).astype(np.int64)
    y = (X[:, :5].sum(axis=1) > 8).astype(np.int64)
    if y.sum() in (0, n):
        y[: n // 3] = 0
        y[n // 3 :] = 1
    model = PartialResponseModel(seed=0).fit(X, y)
    selector = ExpectedInfoGainSelector(AssociationTables(X))
    return model, selector, X, y, dynamic_trajectory, fixed_trajectory


def test_fixed_budget_equals_s0_on_same_trajectory():
    from p21.stop_semantics import StopRule, apply_stop

    model, selector, X, y, dynamic_trajectory, fixed_trajectory = _engine()
    order = list(range(1, 91))
    FS = fixed_trajectory(model, order, X, max_steps=3)
    PS, _ = dynamic_trajectory(model, selector, X, max_steps=3)

    assert FS.shape == (len(X), 4)
    assert PS.shape == (len(X), 4)

    for k in (0, 1, 2, 3):
        rule = StopRule("S0", max_items=k, thr=0.5)
        cost_f, pred_f, _ = apply_stop(FS, rule)
        assert np.all(cost_f == k)
        assert np.array_equal(pred_f, (FS[:, k] >= 0.5).astype(int))

    # 动态轨迹的 S0 预算分支同样等于「答完 k 题的概率」
    rule = StopRule("S0", max_items=2, thr=0.5)
    cost_d, pred_d, _ = apply_stop(PS, rule)
    assert np.all(cost_d == 2)
    assert np.array_equal(pred_d, (PS[:, 2] >= 0.5).astype(int))


def test_s3_with_no_positive_threshold_matches_s0():
    """hi 取不可能值、lo 取 -1 时，S3 的早停分支不得触发。"""
    from p21.stop_semantics import StopRule, apply_stop

    model, selector, X, y, dynamic_trajectory, _ = _engine()
    PS, _ = dynamic_trajectory(model, selector, X, max_steps=2)

    s0 = StopRule("S0", max_items=2, thr=0.5)
    s3 = StopRule("S3", max_items=2, hi=2.0, lo=-1.0, thr=0.5)
    c0, p0, _ = apply_stop(PS, s0)
    c3, p3, r3 = apply_stop(PS, s3)
    assert np.array_equal(c0, c3)
    assert np.array_equal(p0, p3)
    assert np.all(r3 == 1)  # 全部由预算触发


def test_fixed_trajectory_is_deterministic():
    model, selector, X, y, _, fixed_trajectory = _engine()
    order = list(range(1, 91))
    a = fixed_trajectory(model, order, X, max_steps=2)
    b = fixed_trajectory(model, order, X, max_steps=2)
    assert np.array_equal(a, b)
