"""逐步共同停止器：与 `p21.stop_semantics.StopRule`（S3）语义逐点一致。

两者用独立代码实现，`tests/test_stop.py` 用全概率网格对拍；Phase 3 的三类策略
（固定序 / EIG / 动态风险 Greedy）共用同一个 `StopPolicy` 实例，停止权利只在这里。
"""

from __future__ import annotations

from dataclasses import dataclass

from .constants import (
    REASON_ASK,
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    STOP_MIN_ITEMS,
)


@dataclass(frozen=True)
class StopPolicy:
    max_items: int
    hi: float
    lo: float
    thr: float
    min_items: int = STOP_MIN_ITEMS

    def __post_init__(self) -> None:
        if self.max_items < 0:
            raise ValueError("max_items must be non-negative")
        if self.min_items < 0:
            raise ValueError("min_items must be non-negative")
        if not 0.0 <= self.lo <= 1.0 or not 0.0 <= self.hi <= 1.0:
            raise ValueError("hi and lo must lie in [0, 1]")
        if not 0.0 <= self.thr <= 1.0:
            raise ValueError("thr must lie in [0, 1]")
        if self.lo > self.hi:
            raise ValueError("lo must not exceed hi")


@dataclass(frozen=True)
class StopDecision:
    stop: bool
    prediction: int | None
    reason: int


def decide(policy: StopPolicy, p: float, n_answered: int) -> StopDecision:
    """按 p21 S3 语义判定下一步；预算判定优先于早停判定。"""
    if n_answered >= policy.max_items:
        return StopDecision(True, int(p >= policy.thr), REASON_BUDGET)
    if n_answered >= policy.min_items:
        if p >= policy.hi:
            return StopDecision(True, 1, REASON_EARLY_POSITIVE)
        if p <= policy.lo:
            return StopDecision(True, 0, REASON_EARLY_NEGATIVE)
    return StopDecision(False, None, REASON_ASK)


def stop_action(decision: StopDecision):
    """把停止判定翻译成环境动作，避免调用方自己拼 kind。"""
    from .env import Action

    if not decision.stop:
        raise ValueError("decision does not stop")
    return Action.stop_pos() if decision.prediction == 1 else Action.stop_neg()


__all__ = ["StopDecision", "StopPolicy", "decide", "stop_action"]
