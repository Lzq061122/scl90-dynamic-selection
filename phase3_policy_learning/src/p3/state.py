"""策略唯一可见的状态：不可变的 mask + 分数快照。

策略永远拿不到环境对象或完整答卷；它只拿到本类的实例，内部是 tuple，
`to_arrays()` 返回副本，因此外部修改不会污染环境内部状态。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import MAX_ANSWER, MIN_ANSWER, N_ITEMS, UNANSWERED


@dataclass(frozen=True)
class VisibleState:
    """90 位 mask 与 90 个分数，未答为 -1。"""

    mask: tuple[int, ...]
    values: tuple[int, ...]
    n_answered: int

    def __post_init__(self) -> None:
        if len(self.mask) != len(self.values):
            raise ValueError("mask and values must have the same length")
        if not 1 <= len(self.mask) <= N_ITEMS:
            raise ValueError(f"state must cover 1-{N_ITEMS} items")
        if self.n_answered != sum(self.mask):
            raise ValueError("n_answered must equal sum(mask)")
        for m, v in zip(self.mask, self.values):
            if m not in (0, 1):
                raise ValueError("mask entries must be 0 or 1")
            if m == 1 and not (MIN_ANSWER <= v <= MAX_ANSWER):
                raise ValueError("answered value outside 0-4")
            if m == 0 and v != UNANSWERED:
                raise ValueError("unanswered value must be -1")

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """返回独立副本，供外部计算使用。"""
        return (
            np.asarray(self.mask, dtype=np.int64),
            np.asarray(self.values, dtype=np.int64),
        )

    def answered_items(self) -> list[int]:
        """已答题号，1-based，升序。"""
        return [i + 1 for i, m in enumerate(self.mask) if m]

    def is_answered(self, item: int) -> bool:
        return bool(self.mask[item - 1])

    def as_row(self) -> np.ndarray:
        """预测器输入行：未答为 NaN，已答为 0-4。"""
        row = np.full(len(self.mask), np.nan, dtype=float)
        for i, m in enumerate(self.mask):
            if m:
                row[i] = float(self.values[i])
        return row

    def with_answer(self, item: int, value: int) -> "VisibleState":
        """返回把 item（1-based）设为 value 的新状态，原状态不变。"""
        if not 1 <= item <= N_ITEMS:
            raise ValueError("item outside 1-90")
        if self.mask[item - 1]:
            raise ValueError("item already answered")
        if not MIN_ANSWER <= value <= MAX_ANSWER:
            raise ValueError("value outside 0-4")
        mask = list(self.mask)
        values = list(self.values)
        mask[item - 1] = 1
        values[item - 1] = int(value)
        return VisibleState(tuple(mask), tuple(values), self.n_answered + 1)


def empty_state(n_items: int = N_ITEMS) -> VisibleState:
    return VisibleState(
        mask=tuple([0] * n_items),
        values=tuple([UNANSWERED] * n_items),
        n_answered=0,
    )
