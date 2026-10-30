"""选题策略：只返回下一个要问的题，是否停止由 `stop.StopPolicy` 决定。

因此所有策略在停止权利上完全同权——它们不能自己停止，也不能因为"没有好问题"
而跳过提问（预算未到就必须问）。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .env import Action, ActionError
from .state import VisibleState


class Policy(Protocol):
    name: str

    def select(self, state: VisibleState, p: float) -> Action: ...


class FixedOrderPolicy:
    """按给定顺序提问，跳过已答项。"""

    name = "fixed_order"

    def __init__(self, order) -> None:
        self.order = [int(i) for i in order]
        if len(set(self.order)) != len(self.order):
            raise ValueError("order contains duplicate items")
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def select(self, state: VisibleState, p: float) -> Action:
        while self._cursor < len(self.order):
            item = self.order[self._cursor]
            self._cursor += 1
            if not state.is_answered(item):
                return Action.ask(item)
        raise ActionError("fixed order exhausted but episode is not terminal")


class AllPositivePolicy:
    name = "all_positive"

    def select(self, state: VisibleState, p: float) -> Action:
        raise ActionError("all-positive baseline never asks")


class AllNegativePolicy:
    name = "all_negative"

    def select(self, state: VisibleState, p: float) -> Action:
        raise ActionError("all-negative baseline never asks")


class CallablePolicy:
    """把「状态 → 题号」的函数包装成策略，便于测试与合成实验。"""

    def __init__(self, name: str, chooser) -> None:
        self.name = name
        self._chooser = chooser

    def select(self, state: VisibleState, p: float) -> Action:
        item = self._chooser(state, p)
        if item is None:
            raise ActionError("chooser returned no item")
        return Action.ask(int(item))


__all__ = [
    "AllNegativePolicy",
    "AllPositivePolicy",
    "CallablePolicy",
    "FixedOrderPolicy",
    "Policy",
]
