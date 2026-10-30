"""受约束回放环境：策略只能通过 reset/step 看到已揭示的题。

隐藏量 `x`（完整 90 题答卷）与标签 `y` 是环境私有字段，不提供任何读取入口；
`step` 只在动作被接受后返回新状态，非法动作抛错且不改变内部状态。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (
    ACTION_ASK,
    ACTION_STOP_NEG,
    ACTION_STOP_POS,
    ACTIONS,
    ASK_COST,
    DEFAULT_BUDGET,
    MAX_ANSWER,
    MIN_ANSWER,
    N_ITEMS,
    REASON_ASK,
    REASON_POLICY_STOP,
    UNANSWERED,
)
from .state import VisibleState, empty_state


class ActionError(ValueError):
    """非法动作：重复、越界、类型错误、预算耗尽或终止后再 step。"""


@dataclass(frozen=True)
class Action:
    kind: str
    item: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ACTIONS:
            raise ActionError(f"unknown action kind: {self.kind!r}")

    @staticmethod
    def ask(item: object) -> "Action":
        return Action(ACTION_ASK, item)  # type: ignore[arg-type]

    @staticmethod
    def stop_pos() -> "Action":
        return Action(ACTION_STOP_POS)

    @staticmethod
    def stop_neg() -> "Action":
        return Action(ACTION_STOP_NEG)


@dataclass(frozen=True)
class StepResult:
    state: VisibleState
    reward: float
    done: bool
    prediction: int | None
    reason: int


class ReplayEnv:
    """单份完整答卷上的部分可观察回放环境。

    参数
    ----
    x : 长度 90、取值 0-4 的整数答卷。
    y : 冻结 R0 标签，只用于计算终止奖励，不进入策略观测。
    budget : 主预算 B，达到后 ASK 全部屏蔽，必须显式 STOP。
    lambda_fn / lambda_fp : 终止错误惩罚系数，奖励按类别先验收缩。
    p_pos / p_neg : 训练分区的类别先验。
    """

    def __init__(
        self,
        x,
        y: int,
        *,
        budget: int = DEFAULT_BUDGET,
        cost: float = ASK_COST,
        lambda_fn: float = 0.0,
        lambda_fp: float = 0.0,
        p_pos: float = 0.5,
        p_neg: float = 0.5,
    ) -> None:
        arr = np.asarray(x)
        n_items = int(arr.shape[0]) if arr.ndim == 1 else -1
        if arr.ndim != 1 or n_items < 1 or n_items > N_ITEMS:
            raise ValueError(f"x must be a 1-D array of 1-{N_ITEMS} integer scores")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("x must be an integer array")
        if int(arr.min()) < MIN_ANSWER or int(arr.max()) > MAX_ANSWER:
            raise ValueError("x values must lie in 0-4")
        if budget < 0 or budget > n_items:
            raise ValueError(f"budget must lie in 0-{n_items}")
        if p_pos <= 0 or p_neg <= 0:
            raise ValueError("class priors must be positive")

        self._n_items = n_items
        self._x = arr.astype(np.int64, copy=True)
        self._y = int(y)
        self._budget = int(budget)
        self._cost = float(cost)
        self._lambda_fn = float(lambda_fn)
        self._lambda_fp = float(lambda_fp)
        self._p_pos = float(p_pos)
        self._p_neg = float(p_neg)
        self._state = empty_state(self._n_items)
        self._done = False

    @property
    def n_items(self) -> int:
        return self._n_items

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def done(self) -> bool:
        return self._done

    @property
    def state(self) -> VisibleState:
        return self._state

    def reset(self) -> VisibleState:
        self._state = empty_state(self._n_items)
        self._done = False
        return self._state

    def step(self, action: Action) -> StepResult:
        if not isinstance(action, Action):
            raise ActionError("action must be an Action instance")
        if self._done:
            raise ActionError("episode already terminated")
        if action.kind == ACTION_ASK:
            return self._ask(action.item)
        return self._stop(action.kind)

    def _ask(self, item) -> StepResult:
        if isinstance(item, bool):
            raise ActionError("item must be an integer item number, not bool")
        if not isinstance(item, (int, np.integer)):
            raise ActionError(f"item must be an integer item number, got {type(item).__name__}")
        item = int(item)
        if item < 1 or item > self._n_items:
            raise ActionError(f"item {item} outside 1-{self._n_items}")
        if self._state.mask[item - 1]:
            raise ActionError(f"item {item} already answered")
        if self._state.n_answered >= self._budget:
            raise ActionError(f"budget {self._budget} exhausted; ASK is masked")

        value = int(self._x[item - 1])
        mask = list(self._state.mask)
        values = list(self._state.values)
        mask[item - 1] = 1
        values[item - 1] = value
        self._state = VisibleState(
            mask=tuple(mask),
            values=tuple(values),
            n_answered=self._state.n_answered + 1,
        )
        return StepResult(
            state=self._state,
            reward=-self._cost,
            done=False,
            prediction=None,
            reason=REASON_ASK,
        )

    def _stop(self, kind: str) -> StepResult:
        prediction = 1 if kind == ACTION_STOP_POS else 0
        penalty = 0.0
        if prediction == 0 and self._y == 1:
            penalty = self._lambda_fn / self._p_pos
        elif prediction == 1 and self._y == 0:
            penalty = self._lambda_fp / self._p_neg
        self._done = True
        return StepResult(
            state=self._state,
            reward=-penalty,
            done=True,
            prediction=prediction,
            reason=REASON_POLICY_STOP,
        )


def replay_visibility(env: ReplayEnv) -> list[int]:
    """调试辅助：返回当前已揭示题号，不泄露分数。"""
    return env.state.answered_items()


def unanswered_count(env: ReplayEnv) -> int:
    return N_ITEMS - env.state.n_answered


def unseen_values(env: ReplayEnv) -> np.ndarray:
    """仅用于独立评分器读取完整答卷；策略不得调用。"""
    return np.array(env._x, copy=True)  # noqa: SLF001


__all__ = [
    "ACTION_ASK",
    "ACTION_STOP_NEG",
    "ACTION_STOP_POS",
    "Action",
    "ActionError",
    "ReplayEnv",
    "StepResult",
    "UNANSWERED",
]
