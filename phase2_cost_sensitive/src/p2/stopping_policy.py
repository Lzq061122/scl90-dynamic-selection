"""停止策略：固定题量 或 基于部分答卷概率的动态停止。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StoppingRule:
    mode: str  # "fixed" | "dynamic"
    max_items: int
    hi: float = 1.01
    lo: float = -0.01
    thr: float = 0.5
    min_items: int = 0  # 概率早停的题量下限；题量预算不受它约束

    def decide(self, p: float, n_answered: int) -> tuple[str, int | None]:
        if self.mode == "dynamic" and n_answered >= self.min_items:
            if p >= self.hi:
                return "STOP", 1
            if p <= self.lo:
                return "STOP", 0
        if n_answered >= self.max_items:
            return "STOP", int(p >= self.thr)
        return "ASK", None
