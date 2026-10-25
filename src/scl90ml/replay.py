"""离线回放：只允许读取已提问的题目答案。"""

from __future__ import annotations

import numpy as np

from .config import FACTOR_SIZE, ITEM_FACTOR_INDEX, MAIN_FACTORS, N_ITEMS


class AnswerGuard:
    """把一份完整答卷包装成“只能按需提问”的访问器。

    ask(j) 记录一次真实提问；get(j) 只允许读取已经提问过的题。
    任何对未问题的直接读取都会抛 PermissionError，用于离线泄漏审计。
    """

    def __init__(self, values: np.ndarray):
        self._values = np.asarray(values)
        self.asked: set[int] = set()
        self.log: list[tuple[int, int]] = []

    def ask(self, item_index: int) -> int:
        if item_index in self.asked:
            raise RuntimeError(f"item {item_index} already asked")
        self.asked.add(item_index)
        value = int(self._values[item_index])
        self.log.append((item_index, value))
        return value

    def get(self, item_index: int) -> int:
        if item_index not in self.asked:
            raise PermissionError(
                f"attempted to read unanswered item {item_index}"
            )
        return int(self._values[item_index])


def _leaf_probability(raw_value) -> np.ndarray:
    arr = np.asarray(raw_value, dtype=float).ravel()
    total = arr.sum()
    if total <= 0:
        raise ValueError("leaf has no class counts")
    return arr / total


def replay_tree(tree, guard: AnswerGuard) -> dict:
    """沿决策树路径回放；同一路径上重复出现的题只读缓存，不重复提问。"""
    node = 0
    path_items: list[int] = []
    answers: list[int] = []
    proba = None
    leaf_id = -1

    while True:
        left = int(tree.children_left[node])
        if left == -1:
            leaf_id = node
            proba = _leaf_probability(tree.value[node])
            break
        feature = int(tree.feature[node])
        if feature in guard.asked:
            value = guard.get(feature)
        else:
            value = guard.ask(feature)
            path_items.append(feature)
            answers.append(value)
        node = (
            int(tree.children_right[node])
            if value > float(tree.threshold[node])
            else left
        )

    return {
        "proba": proba,
        "leaf_id": leaf_id,
        "items": path_items,
        "answers": answers,
        "distinct_items": len(path_items),
    }


def next_question(tree, answered: dict[int, int]) -> dict:
    """给定已问题目及分数，返回下一道该问的题（题号 1–90）或停止。

    这是发给受测者的运行时接口：每个回合只调用一次，模型不会看到 answered 之外的题。
    返回 ``{"next_item": int | None, "proba": float | None}``；``next_item`` 为 None
    表示路径已到叶节点，``proba`` 为该叶的阳性概率。
    """
    inner = tree.tree_ if hasattr(tree, "tree_") else tree
    node = 0
    while True:
        left = int(inner.children_left[node])
        if left == -1:
            return {"next_item": None, "proba": float(_leaf_probability(inner.value[node])[1])}
        feature = int(inner.feature[node])
        item = feature + 1
        if item not in answered:
            return {"next_item": item, "proba": None}
        node = (
            int(inner.children_right[node])
            if int(answered[item]) > float(inner.threshold[node])
            else left
        )


def replay_fixed(model, x: np.ndarray, order: list[int], k: int) -> np.ndarray:
    """固定题序方案：问前 k 题后输出模型概率。"""
    cols = [item - 1 for item in order[:k]]
    return model.predict_proba(np.asarray(x)[cols].reshape(1, -1))[0]


def bound_early_stop(x: np.ndarray, order: list[int]) -> dict:
    """既有确定性上下界早停规则（只用于基线复现，不作为动态模型）。

    当且仅当在剩余题目任意作答下总体标签都已确定时停止。
    """
    x = np.asarray(x)
    sums = np.zeros(len(MAIN_FACTORS), dtype=np.int64)
    counts = np.zeros(len(MAIN_FACTORS), dtype=np.int64)
    sizes = np.array([FACTOR_SIZE[name] for name in MAIN_FACTORS], dtype=np.int64)
    total = 0
    positive_count = 0
    asked = 0

    for item in order:
        idx = item - 1
        value = int(x[idx])
        total += value
        positive_count += int(value > 0)
        factor = ITEM_FACTOR_INDEX.get(item)
        if factor is not None:
            sums[factor] += value
            counts[factor] += 1
        asked += 1
        remaining = N_ITEMS - asked

        positive_determined = (
            total >= 70
            or positive_count > 43
            or bool(np.any(sums >= sizes))
        )
        negative_determined = (
            total + 4 * remaining < 70
            and positive_count + remaining <= 43
            and bool(np.all(sums + 4 * (sizes - counts) < sizes))
        )

        if positive_determined or negative_determined:
            reason = "early_positive" if positive_determined else "early_negative"
            return {"cost": asked, "label": 1 if positive_determined else 0, "reason": reason}

    label = int(total >= 70 or positive_count > 43 or np.any(sums >= sizes))
    return {
        "cost": asked,
        "label": label,
        "reason": "full_positive" if label == 1 else "full_negative",
    }
