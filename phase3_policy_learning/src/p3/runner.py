"""episode 驱动：每一步先由共同停止器判定，再由策略选题。"""

from __future__ import annotations

from dataclasses import dataclass

from .env import Action, ReplayEnv
from .policies import Policy
from .stop import StopPolicy, decide, stop_action


@dataclass(frozen=True)
class EpisodeTrace:
    items: tuple[int, ...]
    values: tuple[int, ...]
    rewards: tuple[float, ...]
    probabilities: tuple[float, ...]
    prediction: int | None
    reason: int | None
    total_reward: float
    n_answered: int
    done: bool


def run_episode(
    env: ReplayEnv,
    policy: Policy,
    stop_policy: StopPolicy,
    model,
    *,
    immediate_prediction: int | None = None,
) -> EpisodeTrace:
    """跑完一个 episode 并返回完整轨迹。

    `immediate_prediction` 供全阳/全阴基线使用：不提问，直接给出预测。
    """
    state = env.reset()
    rewards: list[float] = []
    probabilities: list[float] = []
    asked: list[int] = []
    asked_values: list[int] = []

    if immediate_prediction is not None:
        action = Action.stop_pos() if immediate_prediction == 1 else Action.stop_neg()
        result = env.step(action)
        rewards.append(result.reward)
        return EpisodeTrace(
            items=(),
            values=(),
            rewards=tuple(rewards),
            probabilities=(),
            prediction=result.prediction,
            reason=None,
            total_reward=float(sum(rewards)),
            n_answered=0,
            done=True,
        )

    while True:
        p = float(model.probability(state))
        probabilities.append(p)
        decision = decide(stop_policy, p, state.n_answered)
        if decision.stop:
            result = env.step(stop_action(decision))
            rewards.append(result.reward)
            return EpisodeTrace(
                items=tuple(asked),
                values=tuple(asked_values),
                rewards=tuple(rewards),
                probabilities=tuple(probabilities),
                prediction=result.prediction,
                reason=decision.reason,
                total_reward=float(sum(rewards)),
                n_answered=state.n_answered,
                done=True,
            )

        action = policy.select(state, p)
        result = env.step(action)
        rewards.append(result.reward)
        asked.append(int(action.item))
        asked_values.append(int(result.state.values[int(action.item) - 1]))
        state = result.state


__all__ = ["EpisodeTrace", "run_episode"]
