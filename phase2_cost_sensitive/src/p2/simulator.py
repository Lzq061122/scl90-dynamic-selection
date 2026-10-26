"""统一策略接口与离线回放。

接口约定（1-based 题号，与对外 API 一致）：
    policy.select(answers) ->
        {"action": "ASK"|"STOP", "next_item": int|None,
         "probability": float, "prediction": int|None, "diagnostics": dict}

answers 是 0-based 的 {题号: 分数} 字典；策略只能看到这个字典，不得接触完整答卷。
"""

from __future__ import annotations

import numpy as np

from scl90ml.replay import AnswerGuard

from .stopping_policy import StoppingRule


class BasePolicy:
    def __init__(self, model, rule: StoppingRule):
        self.model = model
        self.rule = rule

    def select(self, answers: dict[int, int]) -> dict:
        p = self.model.predict_state(answers)
        action, prediction = self.rule.decide(p, len(answers))
        out = {
            "action": action,
            "next_item": None,
            "probability": float(p),
            "prediction": prediction,
            "diagnostics": {"n_answered": len(answers)},
        }
        if action == "ASK":
            out["next_item"] = self._next_item(answers, p)
        return out

    def _next_item(self, answers: dict[int, int], p: float) -> int:  # pragma: no cover
        raise NotImplementedError


class DynamicPolicy(BasePolicy):
    """按期望信息增益选择下一题。"""

    def __init__(self, model, selector, rule: StoppingRule):
        super().__init__(model, rule)
        self.selector = selector

    def _next_item(self, answers: dict[int, int], p: float) -> int:
        best, scored = self.selector.score(self.model, answers, p)
        if best is None:
            raise RuntimeError("no candidate item left")
        self.last_scores = scored
        return int(best) + 1


class FixedPolicy(BasePolicy):
    """按给定题序逐题询问，停止规则与动态策略共用同一模型。"""

    def __init__(self, model, order: list[int], rule: StoppingRule):
        super().__init__(model, rule)
        self.order = [int(x) for x in order]

    def _next_item(self, answers: dict[int, int], p: float) -> int:
        for item in self.order:
            if (item - 1) not in answers:
                return int(item)
        raise RuntimeError("order exhausted")


def run_episode(policy: BasePolicy, values: np.ndarray, item_limit: int = 90) -> dict:
    """用 AnswerGuard 回放一条完整答卷，返回路径、成本与预测。"""
    guard = AnswerGuard(np.asarray(values))
    answers: dict[int, int] = {}
    path: list[int] = []
    scores: list[int] = []

    while len(answers) < item_limit:
        out = policy.select(answers)
        if out["action"] == "STOP":
            return {
                "prediction": int(out["prediction"]),
                "probability": float(out["probability"]),
                "cost": len(answers),
                "items": path,
                "answers": scores,
                "stop_reason": "policy_stop",
            }
        item = int(out["next_item"])
        idx = item - 1
        if idx in answers:
            raise RuntimeError(f"policy asked item {item} twice")
        answers[idx] = guard.ask(idx)
        path.append(item)
        scores.append(answers[idx])

    p = policy.model.predict_state(answers)
    return {
        "prediction": int(p >= 0.5),
        "probability": float(p),
        "cost": len(answers),
        "items": path,
        "answers": scores,
        "stop_reason": "item_limit",
    }
