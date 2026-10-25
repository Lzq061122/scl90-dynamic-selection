import numpy as np
import pytest

from scl90ml.baselines import bound_early_stop
from scl90ml.config import FACTOR_ITEMS, MAIN_FACTORS
from scl90ml.data import compute_r0_labels
from scl90ml.metrics import binary_metrics, item_stats
from scl90ml.replay import AnswerGuard, next_question, replay_tree
from scl90ml.splits import stratified_group_split


def _zeros():
    return np.zeros(90, dtype=int)


def test_r0_label_uses_three_components():
    X = np.zeros((4, 90), dtype=int)
    # 记录 0：全零 -> 阴性
    # 记录 1：Hostility 六题全为 1 -> 该因子均分 = 1 -> C3 阳性
    for item in FACTOR_ITEMS["Hostility"]:
        X[1, item - 1] = 1
    # 记录 2：总分 70、PST 19，且没有任何因子均分达到 1 -> 仅 C1 阳性
    for factor in MAIN_FACTORS:
        X[2, FACTOR_ITEMS[factor][0] - 1] = 4
    for item in (19, 44, 59, 60, 64, 66, 89):
        X[2, item - 1] = 4
    for item in (4, 9, 14):
        X[2, item - 1] = 2
    # 记录 3：阳性项目数 44 -> C2 阳性
    X[3, :44] = 1
    out = compute_r0_labels(X)
    assert out["y"].tolist() == [0, 1, 1, 1]
    assert out["c3"].tolist() == [0, 1, 0, 0]
    assert out["c1"].tolist() == [0, 0, 1, 0]
    assert out["c2"].tolist() == [0, 0, 0, 1]


def test_group_split_keeps_identical_patterns_together():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 5, size=(20, 90))
    X = np.vstack([base, base, base])
    y = (X.sum(axis=1) >= 70).astype(int)
    groups = np.array([f"g{i}" for i in range(20)] * 3)
    split = stratified_group_split(y, groups, seed=7)
    for name in ("train", "val", "test"):
        assert np.any(split == name)
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1


def test_group_split_is_roughly_stratified():
    rng = np.random.default_rng(1)
    n = 2000
    y = (rng.random(n) < 0.4).astype(int)
    groups = np.array([f"g{i}" for i in range(n)])
    split = stratified_group_split(y, groups, seed=11)
    rates = {name: y[split == name].mean() for name in ("train", "val", "test")}
    assert max(rates.values()) - min(rates.values()) < 0.03
    for name, frac in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs((split == name).mean() - frac) < 0.02


def test_answer_guard_rejects_unasked_access():
    guard = AnswerGuard(np.arange(90))
    with pytest.raises(PermissionError):
        guard.get(3)
    assert guard.ask(3) == 3
    assert guard.get(3) == 3


class _StubTree:
    """根节点与左子节点 повторно使用第 0 题，用于验证“不重复提问”。"""

    def __init__(self):
        self.children_left = np.array([1, -1, -1], dtype=int)
        self.children_right = np.array([2, -1, -1], dtype=int)
        self.feature = np.array([0, -1, -1], dtype=int)
        self.threshold = np.array([1.5, -1.0, -1.0], dtype=float)
        self.value = np.array(
            [[[0.0, 0.0]], [[2.0, 8.0]], [[9.0, 1.0]]], dtype=float
        )


def test_replay_never_asks_same_item_twice_on_a_path():
    tree = _StubTree()
    guard = AnswerGuard(np.array([0] * 90))
    out = replay_tree(tree, guard)
    assert guard.log == [(0, 0)]
    assert out["distinct_items"] == 1
    assert out["leaf_id"] == 1
    assert out["proba"][1] == pytest.approx(0.8)


class _BranchTree:
    """根问第 1 题；答 0 走左支问第 2 题，答 3 走右支问第 3 题。"""

    def __init__(self):
        self.children_left = np.array([1, 3, 3, -1, -1], dtype=int)
        self.children_right = np.array([2, 4, 4, -1, -1], dtype=int)
        self.feature = np.array([0, 1, 2, -1, -1], dtype=int)
        self.threshold = np.array([1.5, 1.5, 1.5, -1.0, -1.0], dtype=float)
        self.value = np.array(
            [[[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]], [[8.0, 2.0]], [[2.0, 8.0]]], dtype=float
        )


def test_next_question_adapts_to_previous_answer():
    tree = _BranchTree()
    assert next_question(tree, {})["next_item"] == 1
    assert next_question(tree, {1: 0})["next_item"] == 2
    assert next_question(tree, {1: 3})["next_item"] == 3


def test_next_question_stops_at_leaf():
    tree = _BranchTree()
    out = next_question(tree, {1: 0, 2: 0})
    assert out["next_item"] is None
    assert out["proba"] == pytest.approx(0.2)


def test_bound_early_stop_positive_detected_early():
    x = np.full(90, 4, dtype=int)
    out = bound_early_stop(x, list(range(1, 91)))
    # 第 3、9、10 题均为 obsessive 因子题，第 10 题后该因子总和 12 已达 10。
    assert out["cost"] == 10
    assert out["label"] == 1
    assert out["reason"] == "early_positive"


def test_bound_early_stop_all_zero_negative_only_after_factor_bounds_clear():
    x = _zeros()
    out = bound_early_stop(x, list(range(1, 91)))
    # 第 90 题属于精神病性因子；该因子需已答 8 题才使 4*剩余 < 10。
    assert out["cost"] == 87
    assert out["label"] == 0
    assert out["reason"] == "early_negative"


def test_binary_metrics_confusion():
    y = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 1, 0])
    m = binary_metrics(y, pred)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["sensitivity"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.5)


def test_item_stats_quantiles():
    s = item_stats(np.array([1, 2, 3, 4, 5]))
    assert s["items_mean"] == pytest.approx(3.0)
    assert s["items_median"] == pytest.approx(3.0)
    assert s["items_min"] == 1
    assert s["items_max"] == 5


def test_label_versions_match_frozen_counts():
    from scl90ml.data import load_dataset
    from scl90ml.stability import label_for

    _, _, comp = load_dataset()
    assert int(label_for(comp, "R0").sum()) == 6302
    assert int(label_for(comp, "R_inclusive").sum()) == 6310
    assert int(label_for(comp, "R_strict").sum()) == 5632


def test_dedup_split_covers_unique_patterns_once():
    from scl90ml.data import load_dataset
    from scl90ml.splits import first_record_per_group

    df, _, _ = load_dataset()
    keep = first_record_per_group(df["pattern_hash"].to_numpy())
    sub = df.iloc[keep]
    assert len(sub) == 13280
    assert sub["pattern_hash"].is_unique
    assert int(sub["all_zero"].sum()) == 1


def test_stability_summary_paired_ci():
    import pandas as pd

    from scl90ml.stability import summarize

    rows = []
    for seed, (d, f) in enumerate([(0.90, 0.80), (0.92, 0.82), (0.88, 0.78)]):
        for method, bal in (("dynamic", d), ("fixed", f)):
            rows.append(
                {
                    "label_version": "R0",
                    "scheme": "group",
                    "seed": seed,
                    "method": method,
                    "params": "",
                    "n_test": 100,
                    "items_mean": 8.0 if method == "dynamic" else 10.0,
                    "accuracy": bal,
                    "sensitivity": bal,
                    "specificity": bal,
                    "balanced_accuracy": bal,
                    "auroc": bal,
                    "val_balanced_accuracy": bal,
                    "n_positive": 50,
                }
            )
    s = summarize(pd.DataFrame(rows)).iloc[0]
    assert s["diff_mean"] == pytest.approx(0.10)
    assert s["diff_ci_low"] < s["diff_mean"] < s["diff_ci_high"]
    assert s["dyn_wins"] == 3
    assert s["n_seeds"] == 3

