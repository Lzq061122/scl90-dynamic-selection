"""Adapter between the frozen 90-item questionnaire and the approximation entry.

The adapter owns everything the learner must never see: the 1-based item numbers,
the questionnaire rows, the R0 label and the class priors.  The learner only ever
receives an encoded ``VisibleState``.
"""

from __future__ import annotations

import numpy as np

from .approx import (
    ID_STOP_NEG,
    ID_STOP_POS,
    N_ITEMS,
    Budget,
    ApproxError,
)
from .scoring import r0_detail
from .smoke import terminal_reward
from .state import VisibleState, empty_state

# Frozen by reviews/REVIEW_12feaee_REAL_ADAPTER_GATE.md.
CHECK_SEED = 20261103
CHECK_RECORDS = 32
CHECK_MAX_EPISODES = 32
CHECK_MAX_ASKS = 1_280
CHECK_MAX_TRANSITIONS = 1_312
CHECK_MAX_GRADIENTS = 0
CHECK_WALL_SECONDS = 300.0
SHORT_PLAN_ASKS = 3
LONG_PLAN_ASKS = 40
SHORT_PLAN_EPISODES = 16
BUDGET = 40


def action_for_item(item: int) -> int:
    """Map a 1-based questionnaire item to its 0-based ASK action id."""
    if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
        raise ValueError("item must be an integer")
    item = int(item)
    if not 1 <= item <= N_ITEMS:
        raise ValueError(f"item must be in 1..{N_ITEMS}, got {item}")
    return item - 1


def item_for_action(action: int) -> int | None:
    """Inverse of :func:`action_for_item`; ``None`` for the two STOP actions."""
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
        raise ValueError("action must be an integer")
    action = int(action)
    if action < 0 or action > ID_STOP_NEG:
        raise ValueError(f"action must be in 0..{ID_STOP_NEG}, got {action}")
    if action >= ID_STOP_POS:
        return None
    return action + 1


def is_stop_action(action: int) -> bool:
    return int(action) in (ID_STOP_POS, ID_STOP_NEG)


def stop_choice(position: int) -> str:
    """Alternate the scripted STOP direction: even positions stop positive."""
    if position < 0:
        raise ValueError("position must be non-negative")
    return "pos" if position % 2 == 0 else "neg"


def plan_for_position(position: int) -> int:
    """First half asks three items, second half fills the budget."""
    if position < 0:
        raise ValueError("position must be non-negative")
    return SHORT_PLAN_ASKS if position < SHORT_PLAN_EPISODES else LONG_PLAN_ASKS


def reward_for_stop(
    prediction: int,
    label: int,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> float:
    """Terminal reward; identical formula to the shared environment."""
    return terminal_reward(prediction, label, lambda_fn, lambda_fp, p_pos, p_neg)


def reference_reward(
    prediction: int,
    label: int,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> float:
    """Independent recomputation used only to cross-check the adapter.

    Deliberately written as an explicit branch instead of calling the shared
    helper, so a shared formula error cannot pass this check.
    """
    prediction = int(prediction)
    label = int(label)
    if prediction == label:
        return 0.0
    if label == 1 and prediction == 0:
        return -(float(lambda_fn) / float(p_pos))
    if label == 0 and prediction == 1:
        return -(float(lambda_fp) / float(p_neg))
    raise ApproxError(f"unreachable prediction/label pair {prediction}/{label}")


class RealCase:
    """One questionnaire row, already labelled, with an untouched visible state."""

    __slots__ = ("index", "values", "label", "state")

    def __init__(self, index: int, values: np.ndarray, label: int) -> None:
        self.index = int(index)
        self.values = tuple(int(v) for v in values)
        self.label = int(label)
        self.state = empty_state(N_ITEMS)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RealCase(index={self.index}, n_answered={self.state.n_answered})"


def case_from_values(values, *, index: int) -> RealCase:
    arr = np.asarray(values)
    if arr.shape != (N_ITEMS,):
        raise ValueError(f"expected {N_ITEMS} item values, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not bool(np.all(np.equal(np.mod(arr, 1), 0))):
            raise ValueError("item values must be integral")
    ints = arr.astype(np.int64)
    if ints.min() < 0 or ints.max() > 4:
        raise ValueError("item values must lie in 0..4")
    detail = r0_detail(ints)
    return RealCase(index=index, values=ints, label=int(detail["y"]))


FROZEN_CONTRACT = {
    "seed": CHECK_SEED,
    "subjects": CHECK_RECORDS,
    "budget": BUDGET,
    "max_asks": CHECK_MAX_ASKS,
    "max_transitions": CHECK_MAX_TRANSITIONS,
    "wall_seconds": CHECK_WALL_SECONDS,
}


def contract_violations(
    *,
    seed: int,
    subjects: int,
    budget: int,
    max_asks: int,
    max_transitions: int,
    wall_seconds: float,
) -> list[str]:
    """Name every requested value that differs from the frozen replay contract.

    The CLI arguments are a restatement of the frozen contract, not a knob: a
    larger limit has to come from a new authorisation, so it is refused here.
    """
    requested = {
        "seed": int(seed),
        "subjects": int(subjects),
        "budget": int(budget),
        "max_asks": int(max_asks),
        "max_transitions": int(max_transitions),
        "wall_seconds": float(wall_seconds),
    }
    return [
        f"{name}={requested[name]!r} != frozen {FROZEN_CONTRACT[name]!r}"
        for name in FROZEN_CONTRACT
        if requested[name] != FROZEN_CONTRACT[name]
    ]


def check_budget(**overrides) -> Budget:
    """The frozen budget of the zero-update replay."""
    params = {
        "max_episodes": CHECK_MAX_EPISODES,
        "max_asks": CHECK_MAX_ASKS,
        "max_transitions": CHECK_MAX_TRANSITIONS,
        "max_gradients": CHECK_MAX_GRADIENTS,
        "wall_seconds": CHECK_WALL_SECONDS,
    }
    params.update(overrides)
    return Budget(**params)


class FrozenLearner:
    """Context manager that turns every learning call into an error.

    Used by the zero-update replay so ``gradients == 0`` is proven by an
    exception, not by a log line that a different code path could satisfy.
    """

    def __init__(self, agent) -> None:
        self.agent = agent
        self._saved: dict[str, object] = {}
        self.forbidden_calls = 0

    def _forbid(self, name: str, original):  # noqa: ANN001 - generic callable
        def blocked(*args, **kwargs):
            self.forbidden_calls += 1
            raise ApproxError(f"{name} is forbidden in the zero-update replay")

        return blocked

    def __enter__(self) -> "FrozenLearner":
        for name in ("remember", "maybe_update", "_update_once", "sync_target"):
            self._saved[name] = getattr(self.agent, name)
            setattr(self.agent, name, self._forbid(name, self._saved[name]))
        for name in ("step", "zero_grad"):
            self._saved[f"optimizer.{name}"] = getattr(self.agent.optimizer, name)
            setattr(self.agent.optimizer, name, self._forbid(name, self._saved[f"optimizer.{name}"]))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        for name in ("remember", "maybe_update", "_update_once", "sync_target"):
            setattr(self.agent, name, self._saved[name])
        for name in ("step", "zero_grad"):
            setattr(self.agent.optimizer, name, self._saved[f"optimizer.{name}"])
        return False
