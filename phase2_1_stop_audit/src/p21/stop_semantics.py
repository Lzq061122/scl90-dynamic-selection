"""Phase 2.1 唯一权威的停止语义，离线与逐步回放共用同一份判定代码。

语义（对已答题量 n、当前阳性概率 p）：

1. ``n >= max_items``：预算耗尽，动作是 STOP，按 ``p >= thr`` 分类。
   预算判定优先于早停判定——达到预算点时不存在"提前"一说。
2. ``n >= min_items`` 且该模式允许对应动作：
   - 允许提前判阳且 ``p >= hi`` → STOP，判阳。
   - 允许提前判阴且 ``p <= lo`` → STOP，判阴。
3. 其余情况继续提问。

S0/S1/S2 的"关闭"是程序语义上的开关（``allow_positive`` / ``allow_negative``），
不依赖 ``hi=1.01``、``lo=-0.01`` 这类有限数值模拟。
"""

from __future__ import annotations

from dataclasses import dataclass

MODES = ("S0", "S1", "S2", "S3")

# 关闭一个动作时使用的占位阈值：只在语义开关同时打开时才会被读到
_NEVER = 2.0

REASON_ASK = 0
REASON_BUDGET = 1
REASON_EARLY_POSITIVE = 2
REASON_EARLY_NEGATIVE = 3


@dataclass(frozen=True)
class StopRule:
    """四类停止策略之一。

    mode:
        S0 无提前停止；S1 仅提前判阳；S2 仅提前判阴；S3 双向动态停止。
    """

    mode: str
    max_items: int
    hi: float = _NEVER
    lo: float = -1.0
    thr: float = 0.5
    min_items: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown stop mode: {self.mode}")
        if self.max_items < 0:
            raise ValueError("max_items must be non-negative")
        if self.min_items < 0:
            raise ValueError("min_items must be non-negative")

    @property
    def allow_positive(self) -> bool:
        return self.mode in ("S1", "S3")

    @property
    def allow_negative(self) -> bool:
        return self.mode in ("S2", "S3")

    @property
    def early_stop_enabled(self) -> bool:
        return self.mode != "S0"

    def decide(self, p: float, n_answered: int) -> tuple[str, int | None, int]:
        """返回 (action, prediction, reason)。action 为 "ASK" 时 prediction 为 None。"""
        if n_answered >= self.max_items:
            return "STOP", int(p >= self.thr), REASON_BUDGET
        if self.early_stop_enabled and n_answered >= self.min_items:
            if self.allow_positive and p >= self.hi:
                return "STOP", 1, REASON_EARLY_POSITIVE
            if self.allow_negative and p <= self.lo:
                return "STOP", 0, REASON_EARLY_NEGATIVE
        return "ASK", None, REASON_ASK


def legacy_decide(p: float, n_answered: int, rule) -> tuple[str, int | None]:
    """Phase 2 的 ``StoppingRule.decide``，原样复刻用于审计对拍。

    已知语义差异：达到 max_items 且 p 越过 hi/lo 时，Phase 2 先走早停分支，
    因而忽略 thr；且预算点的判定顺序与 Phase 2.1 相反。
    """
    if rule.mode == "dynamic" and n_answered >= rule.min_items:
        if p >= rule.hi:
            return "STOP", 1
        if p <= rule.lo:
            return "STOP", 0
    if n_answered >= rule.max_items:
        return "STOP", int(p >= rule.thr)
    return "ASK", None


def rule_from_dict(cfg: dict) -> StopRule:
    """把选参输出里的配置字典还原成 StopRule。"""
    return StopRule(
        mode=cfg["mode"],
        max_items=int(cfg["max_items"]),
        hi=float(cfg.get("hi", _NEVER)),
        lo=float(cfg.get("lo", -1.0)),
        thr=float(cfg.get("thr", 0.5)),
        min_items=int(cfg.get("min_items", 0)),
    )


def apply_stop(PS, rule: StopRule):
    """把停止规则套到概率轨迹上。

    参数
    ----
    PS : ndarray, shape (n, k_max + 1)
        第 k 列是已答 k 题时的阳性概率。

    返回
    ----
    cost : ndarray (n,) 实际提问数
    pred : ndarray (n,) 预测标签
    reason : ndarray (n,) 停止原因编码
    """
    import numpy as np

    PS = np.asarray(PS, dtype=float)
    n, cols = PS.shape
    k_total = cols - 1
    limit = min(rule.max_items, k_total)

    pred_budget = (PS[:, limit] >= rule.thr).astype(int)
    cost = np.full(n, limit, dtype=int)
    pred = pred_budget.copy()
    reason = np.full(n, REASON_BUDGET if limit < rule.max_items else REASON_BUDGET, dtype=int)

    if rule.early_stop_enabled and limit > 0:
        hit = np.zeros((n, cols), dtype=bool)
        pos = (PS >= rule.hi) if rule.allow_positive else np.zeros_like(hit)
        neg = (PS <= rule.lo) if rule.allow_negative else np.zeros_like(hit)
        hit = pos | neg
        if rule.min_items:
            hit[:, : min(rule.min_items, cols)] = False
        # 预算点及其之后不由早停处理，避免与预算判定竞争
        hit[:, limit:] = False
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        stopped = first >= 0
        if stopped.any():
            rows = np.arange(n)[stopped]
            cost[rows] = first[rows]
            pred[rows] = np.where(pos[rows, first[rows]], 1, 0)
            reason[rows] = np.where(
                pos[rows, first[rows]], REASON_EARLY_POSITIVE, REASON_EARLY_NEGATIVE
            )
    return cost, pred, reason


def apply_stop_legacy(PS, hi: float, lo: float, thr: float, max_items: int, min_items: int = 0):
    """Phase 2 的 ``p2.evaluation.apply_stop`` 原样复刻，用于量化旧实现的偏差。"""
    import numpy as np

    PS = np.asarray(PS, dtype=float)
    n, cols = PS.shape
    k_total = cols - 1
    limit = min(max_items, k_total)
    hit = (PS >= hi) | (PS <= lo)
    if min_items:
        hit[:, :min_items] = False
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), k_total)
    cost = np.minimum(first, limit)
    pred = (PS[np.arange(n), cost] >= thr).astype(int)
    return cost, pred
