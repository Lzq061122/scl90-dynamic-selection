"""决策树的训练、调参与复杂度统计。"""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .config import BAL_ACC_TOLERANCE
from .metrics import binary_metrics, threshold_sweep


def fit_tree(
    X: np.ndarray,
    y: np.ndarray,
    max_depth: int | None,
    min_samples_leaf: int,
    class_weight: str | None,
    seed: int,
) -> DecisionTreeClassifier:
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
    )
    tree.fit(X, y)
    return tree


def tune_threshold(proba: np.ndarray, y: np.ndarray) -> tuple[float, list[dict]]:
    candidates = np.round(np.unique(proba), 4)
    candidates = np.unique(np.concatenate(([0.05, 0.5, 0.95], candidates)))
    table = threshold_sweep(y, proba, candidates)
    best = max(table, key=lambda r: (r["balanced_accuracy"], r["accuracy"]))
    return float(best["threshold"]), table


def tree_complexity(tree: DecisionTreeClassifier) -> dict:
    left = tree.tree_.children_left
    right = tree.tree_.children_right
    feature = tree.tree_.feature
    depth = tree.get_depth()
    return {
        "depth": int(depth),
        "leaves": int(tree.get_n_leaves()),
        "nodes": int(tree.tree_.node_count),
        "split_nodes": int((left != -1).sum()),
        "used_features": int(len(set(feature[left != -1].tolist()))),
    }


def split_usage(tree: DecisionTreeClassifier) -> dict[int, int]:
    """统计每个题号在树中作为分裂条件的次数（含同题多处使用）。"""
    left = tree.tree_.children_left
    feature = tree.tree_.feature
    counts: dict[int, int] = {}
    for node in np.where(left != -1)[0]:
        item = int(feature[node]) + 1
        counts[item] = counts.get(item, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def node_depths(tree: DecisionTreeClassifier) -> np.ndarray:
    left = tree.tree_.children_left
    right = tree.tree_.children_right
    depths = np.zeros(tree.tree_.node_count, dtype=int)
    stack = [0]
    while stack:
        node = stack.pop()
        if left[node] == -1:
            continue
        depths[left[node]] = depths[node] + 1
        depths[right[node]] = depths[node] + 1
        stack.extend((left[node], right[node]))
    return depths


def select_config(rows: list[dict], tolerance: float = BAL_ACC_TOLERANCE) -> dict:
    """预注册规则：平衡准确率不低于最优值 tolerance 的配置里选平均题量最少者。"""
    best_bal = max(row["val_balanced_accuracy"] for row in rows)
    eligible = [r for r in rows if r["val_balanced_accuracy"] >= best_bal - tolerance]
    eligible.sort(
        key=lambda r: (
            r["val_items_mean"],
            r["val_balanced_accuracy"] * -1,
            r["depth"] if r["depth"] is not None else 10**6,
            -r["min_samples_leaf"],
        )
    )
    return eligible[0]


def evaluate_tree_paths(tree, X: np.ndarray, threshold: float) -> dict:
    from .replay import AnswerGuard, replay_tree

    pred = np.empty(len(X), dtype=int)
    costs = np.empty(len(X), dtype=int)
    proba = np.empty(len(X), dtype=float)
    leaf_ids = np.empty(len(X), dtype=int)
    paths = []
    for i, row in enumerate(X):
        guard = AnswerGuard(row)
        out = replay_tree(tree.tree_, guard)
        proba[i] = out["proba"][1]
        pred[i] = int(proba[i] >= threshold)
        costs[i] = out["distinct_items"]
        leaf_ids[i] = out["leaf_id"]
        paths.append(out)
    return {
        "pred": pred,
        "proba": proba,
        "cost": costs,
        "leaf_id": leaf_ids,
        "paths": paths,
    }


def metrics_with_cost(y: np.ndarray, out: dict) -> dict:
    m = binary_metrics(y, out["pred"], out["proba"])
    m["items_mean"] = float(out["cost"].mean())
    return m
