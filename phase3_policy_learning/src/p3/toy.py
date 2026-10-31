"""A deliberately tiny tabular value learner on two exactly solvable toy tasks.

This module exists to answer one narrow question: can a sampled tabular
Q-learner recover the long-horizon value of the *information synergy* task,
where a one-step risk rule cannot?  It must not be read as Phase3 evidence on
real SCL-90 data; nothing here touches the questionnaire, the factor map or the
frozen R0 rule.

Frozen mechanics for both tasks (declared in the scoping review, not tuned):

* three binary items, answers 0/1;
* ASK costs ``ASK_COST``, a wrong terminal verdict costs ``WRONG_COST``,
  a correct one costs nothing, ``gamma = 1`` and terminals never bootstrap;
* at most three ASK steps, repeats rejected, ``STOP`` always legal;
* rewards are fixed here and are *not* the SCL-90 ``lambda``/``c`` settings.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Mapping, Sequence

import numpy as np

from .state import VisibleState, empty_state

TASK_XOR = "xor"
TASK_CONTROL = "control"

ASK_COST = 0.01
WRONG_COST = 1.0

ASK_ITEM = "ask"
STOP_POS = "stop_pos"
STOP_NEG = "stop_neg"

ID_ASK_1 = 0
ID_ASK_2 = 1
ID_ASK_3 = 2
ID_STOP_POS = 3
ID_STOP_NEG = 4
N_IDS = 5
_ASK_IDS = (ID_ASK_1, ID_ASK_2, ID_ASK_3)

PRESET_SEEDS = (0, 1, 2)
MAX_EPISODES_TOTAL = 60_000
MAX_ASKS_TOTAL = 180_000
MAX_WALL_SECONDS = 300.0


class ToyActionError(ValueError):
    """An action that the toy environment refuses instead of silently fixing."""


@dataclass(frozen=True)
class ToyTask:
    """A full joint distribution over three binary items plus its label rule."""

    name: str
    joint: Mapping[tuple[int, int, int], float]
    label_items: tuple[int, int]
    xor: bool

    @property
    def n_items(self) -> int:
        return len(next(iter(self.joint)))

    def label(self, values: Mapping[int, int]) -> int:
        first = int(values[self.label_items[0]])
        if not self.xor:
            return first
        return int(first ^ int(values[self.label_items[1]]))

    def entries(self) -> tuple[tuple[tuple[int, ...], float], ...]:
        return tuple(sorted(self.joint.items()))


def _xor_task() -> ToyTask:
    joint: dict[tuple[int, int, int], float] = {}
    for a in (0, 1):
        for b in (0, 1):
            y = a ^ b
            for z in (0, 1):
                joint[(a, b, z)] = 0.25 * (0.8 if z == y else 0.2)
    return ToyTask(name=TASK_XOR, joint=joint, label_items=(1, 2), xor=True)


def _control_task() -> ToyTask:
    joint = {(a, b, z): 0.125 for a in (0, 1) for b in (0, 1) for z in (0, 1)}
    return ToyTask(name=TASK_CONTROL, joint=joint, label_items=(1, 2), xor=False)


TASK_XOR_SPEC = _xor_task()
TASK_CONTROL_SPEC = _control_task()
TASK_BY_NAME = {TASK_XOR: TASK_XOR_SPEC, TASK_CONTROL: TASK_CONTROL_SPEC}


# ---------------------------------------------------------------- environment


def _resolve(task: ToyTask | str) -> ToyTask:
    if isinstance(task, str):
        try:
            return TASK_BY_NAME[task]
        except KeyError as exc:
            raise ToyActionError(f"unknown toy task {task!r}") from exc
    return task


@dataclass(frozen=True)
class ToyStep:
    state: VisibleState
    reward: float
    done: bool
    prediction: int | None


class ToyEnv:
    """Single-episode environment; the reward depends on the hidden label only."""

    def __init__(self, task: ToyTask | str, answers: Sequence[int]) -> None:
        task = _resolve(task)
        values = tuple(int(v) for v in answers)
        if len(values) != task.n_items:
            raise ToyActionError("answers must cover every item")
        if any(v not in (0, 1) for v in values):
            raise ToyActionError("answers must be 0 or 1")
        self.task = task
        self._answers = values
        self._done = False

    def reset(self) -> VisibleState:
        self._done = False
        return empty_state(self.task.n_items)

    def label(self) -> int:
        return self.task.label({i + 1: v for i, v in enumerate(self._answers)})

    def step(
        self, state: VisibleState, action: str, item: int | None = None
    ) -> tuple[VisibleState, float, bool, dict]:
        if self._done:
            raise ToyActionError("episode already finished")
        if action not in (ASK_ITEM, STOP_POS, STOP_NEG):
            raise ToyActionError(f"unknown action {action!r}")
        if action == ASK_ITEM:
            if item is None or isinstance(item, bool) or not isinstance(item, int):
                raise ToyActionError("ASK needs an integer item")
            if not 1 <= item <= self.task.n_items:
                raise ToyActionError(f"item {item} out of range")
            if state.is_answered(item):
                raise ToyActionError(f"item {item} already answered")
            if state.n_answered >= self.task.n_items:
                raise ToyActionError("item budget exhausted, STOP explicitly")
            nxt = state.with_answer(item, self._answers[item - 1])
            return nxt, -ASK_COST, False, {"prediction": None}
        self._done = True
        prediction = 1 if action == STOP_POS else 0
        reward = 0.0 if prediction == self.label() else -WRONG_COST
        return state, reward, True, {"prediction": prediction}


def legal_ids(state: VisibleState) -> tuple[int, ...]:
    n = len(state.mask)
    ids = [ID_ASK_1 + k for k in range(n) if not state.is_answered(k + 1)]
    ids.extend((ID_STOP_POS, ID_STOP_NEG))
    return tuple(ids)


# ------------------------------------------------------------------ exact DP


def _match(
    task: ToyTask, mask: tuple[int, ...], values: tuple[int, ...]
) -> list[tuple[tuple[int, ...], float]]:
    out = []
    for vec, weight in task.entries():
        if all(values[i] == -1 or values[i] == vec[i] for i in range(len(vec)) if mask[i]):
            out.append((vec, weight))
    return out


def _posterior(
    task: ToyTask, mask: tuple[int, ...], values: tuple[int, ...]
) -> tuple[float, dict[int, float]]:
    matched = _match(task, mask, values)
    mass = sum(w for _, w in matched)
    if mass <= 0.0:
        raise ToyActionError("state has no probability mass")
    out: dict[int, float] = {}
    for vec, weight in matched:
        label = task.label({i + 1: v for i, v in enumerate(vec)})
        out[label] = out.get(label, 0.0) + weight / mass
    return mass, out


def _p_one(task: ToyTask, mask: tuple[int, ...], values: tuple[int, ...]) -> float:
    return _posterior(task, mask, values)[1].get(1, 0.0)


def _item_distribution(
    task: ToyTask, mask: tuple[int, ...], values: tuple[int, ...], index: int
) -> dict[int, float]:
    matched = _match(task, mask, values)
    mass = sum(w for _, w in matched)
    out: dict[int, float] = {}
    for vec, weight in matched:
        out[vec[index]] = out.get(vec[index], 0.0) + weight / mass
    return out


def exact_value(
    task: ToyTask | str, *, ask_cost: float = ASK_COST, wrong_cost: float = WRONG_COST
) -> float:
    """Optimal expected return under the exact joint distribution (no sampling)."""
    task = _resolve(task)
    n = task.n_items
    full = tuple(1 for _ in range(n))

    @lru_cache(maxsize=None)
    def value(mask: tuple[int, ...], values: tuple[int, ...]) -> float:
        p1 = _p_one(task, mask, values)
        best = max(-wrong_cost * (1.0 - p1), -wrong_cost * p1)
        for index in range(n):
            if mask[index]:
                continue
            expect = 0.0
            for outcome, prob in _item_distribution(task, mask, values, index).items():
                nxt_values = list(values)
                nxt_mask = list(mask)
                nxt_mask[index] = 1
                nxt_values[index] = outcome
                expect += prob * value(tuple(nxt_mask), tuple(nxt_values))
            best = max(best, -ask_cost + expect)
        return best

    return float(value(tuple(0 for _ in range(n)), tuple(-1 for _ in range(n))))


def exact_policy(
    task: ToyTask | str, *, ask_cost: float = ASK_COST, wrong_cost: float = WRONG_COST
):
    """Optimal action per state, used only as an independent reference."""
    task = _resolve(task)
    n = task.n_items
    cache: dict[tuple[tuple[int, ...], tuple[int, ...]], str] = {}

    def value_of(mask, values):  # local copy of the DP, no policy dependency
        p1 = _p_one(task, mask, values)
        best = max(-wrong_cost * (1.0 - p1), -wrong_cost * p1)
        for index in range(n):
            if mask[index]:
                continue
            expect = 0.0
            for outcome, prob in _item_distribution(task, mask, values, index).items():
                nm = list(mask)
                nv = list(values)
                nm[index] = 1
                nv[index] = outcome
                expect += prob * value_of(tuple(nm), tuple(nv))
            best = max(best, -ask_cost + expect)
        return best

    def policy(state: VisibleState) -> tuple[str, int | None]:
        mask = tuple(state.mask)
        values = tuple(state.values)
        p1 = _p_one(task, mask, values)
        stop_pos = -wrong_cost * (1.0 - p1)
        stop_neg = -wrong_cost * p1
        best_value = max(stop_pos, stop_neg)
        best_action = STOP_POS if stop_pos >= stop_neg else STOP_NEG
        best_item = None
        for index in range(n):
            if mask[index]:
                continue
            expect = 0.0
            for outcome, prob in _item_distribution(task, mask, values, index).items():
                nm = list(mask)
                nv = list(values)
                nm[index] = 1
                nv[index] = outcome
                expect += prob * value_of(tuple(nm), tuple(nv))
            candidate = -ask_cost + expect
            if candidate > best_value + 1e-12:
                best_value = candidate
                best_action = ASK_ITEM
                best_item = index + 1
        return best_action, best_item

    return policy


def one_step_policy(
    task: ToyTask | str, *, ask_cost: float = ASK_COST, wrong_cost: float = WRONG_COST
):
    """Known-distribution one-step risk greedy: stops whenever no ask pays off."""
    task = _resolve(task)

    def policy(state: VisibleState) -> tuple[str, int | None]:
        mask = tuple(state.mask)
        values = tuple(state.values)
        p1 = _p_one(task, mask, values)

        def loss(p: float) -> float:
            return wrong_cost * min(p, 1.0 - p)

        current = loss(p1)
        best_item = None
        best_gain = 0.0
        for index in range(task.n_items):
            if mask[index]:
                continue
            expect = 0.0
            for outcome, prob in _item_distribution(task, mask, values, index).items():
                nm = list(mask)
                nv = list(values)
                nm[index] = 1
                nv[index] = outcome
                expect += prob * loss(_p_one(task, tuple(nm), tuple(nv)))
            gain = current - expect - ask_cost
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_item = index + 1
        if best_item is None:
            return (STOP_POS if p1 >= 0.5 else STOP_NEG), None
        return ASK_ITEM, best_item

    return policy


def evaluate_policy(
    task: ToyTask | str,
    policy: Callable[[VisibleState], tuple[str, int | None]],
    *,
    ask_cost: float = ASK_COST,
    wrong_cost: float = WRONG_COST,
) -> dict:
    """Exact expectation of a frozen policy over the joint distribution."""
    task = _resolve(task)
    n = task.n_items

    @lru_cache(maxsize=None)
    def walk(mask: tuple[int, ...], values: tuple[int, ...]) -> tuple[float, float, float]:
        state = VisibleState(mask=mask, values=values, n_answered=sum(mask))
        action, item = policy(state)
        p1 = _p_one(task, mask, values)
        if action == STOP_POS:
            return (-wrong_cost * (1.0 - p1), 1.0 - p1, 0.0)
        if action == STOP_NEG:
            return (-wrong_cost * p1, p1, 0.0)
        if action != ASK_ITEM or item is None:
            raise ToyActionError(f"policy returned an unusable action {action!r}")
        index = item - 1
        if mask[index]:
            raise ToyActionError("policy asked an already answered item")
        total_v = total_e = total_a = 0.0
        for outcome, prob in _item_distribution(task, mask, values, index).items():
            nm = list(mask)
            nv = list(values)
            nm[index] = 1
            nv[index] = outcome
            sub_v, sub_e, sub_a = walk(tuple(nm), tuple(nv))
            total_v += prob * sub_v
            total_e += prob * sub_e
            total_a += prob * (sub_a + 1.0)
        return (-ask_cost + total_v, total_e, total_a)

    value, error, asks = walk(tuple(0 for _ in range(n)), tuple(-1 for _ in range(n)))
    return {"value": float(value), "error_rate": float(error), "mean_asks": float(asks)}


def one_step_value(task: ToyTask, **kwargs) -> float:
    return evaluate_policy(task, one_step_policy(task, **kwargs), **kwargs)["value"]


def answer_all_value(task: ToyTask | str, *, wrong_cost: float = WRONG_COST) -> float:
    task = _resolve(task)
    p1 = _p_one(task, tuple(0 for _ in range(task.n_items)), tuple(-1 for _ in range(task.n_items)))
    return -wrong_cost * min(p1, 1.0 - p1)


# ------------------------------------------------------------------ learner


def permute_task(task: ToyTask | str, order: Sequence[int]) -> ToyTask:
    """Relabel items so a learner cannot hard-code 'ask one then two'."""
    task = _resolve(task)
    n = task.n_items
    order = tuple(int(o) for o in order)
    if sorted(order) != list(range(1, n + 1)):
        raise ToyActionError("order must be a permutation of 1..n")
    inverse = {old: new for new, old in enumerate(order, start=1)}
    joint: dict[tuple[int, ...], float] = {}
    for vec, weight in task.entries():
        moved = tuple(vec[order[i] - 1] for i in range(n))
        joint[moved] = joint.get(moved, 0.0) + weight
    moved_items = tuple(inverse[item] for item in task.label_items)
    return ToyTask(
        name=task.name, joint=joint, label_items=moved_items, xor=task.xor
    )


_FALLBACK_PERMUTATIONS = ((2, 3, 1), (3, 1, 2), (1, 3, 2))


def permutation_for_seed(seed: int) -> tuple[int, ...]:
    """Fixed, non-identity relabelling per seed.

    A tabular learner that hard-coded "ask item one then two" would only pay off
    under the identity relabelling, so none of the presets is the identity.
    """
    seed = int(seed)
    return _FALLBACK_PERMUTATIONS[seed % len(_FALLBACK_PERMUTATIONS)]


def _sample_answers(task: ToyTask, rng: random.Random) -> tuple[int, ...]:
    r = rng.random()
    acc = 0.0
    for vec, weight in task.entries():
        acc += weight
        if r <= acc:
            return tuple(int(v) for v in vec)
    return tuple(int(v) for v in task.entries()[-1][0])


def _max_q(q: dict, state: tuple, legal: tuple[int, ...]) -> float:
    return max((q.get((state, a), 0.0) for a in legal), default=0.0)


def _greedy_action(q: dict, state: tuple, legal: tuple[int, ...]) -> int:
    best = legal[0]
    best_value = q.get((state, best), 0.0)
    for action in legal[1:]:
        value = q.get((state, action), 0.0)
        if value > best_value + 1e-12:
            best = action
            best_value = value
    return best


def train_task(
    task: ToyTask | str,
    *,
    episodes: int,
    seed: int,
    epsilon: float = 0.1,
) -> dict:
    """Tabular Q-learning on sampled episodes; never sees the exact solution."""
    task = _resolve(task)
    if episodes <= 0:
        raise ToyActionError("episodes must be positive")
    rng = random.Random(9_000 + int(seed))
    q: dict[tuple[tuple[int, ...], int], float] = {}
    visits: dict[tuple[tuple[int, ...], int], int] = {}
    n = task.n_items
    asks = 0
    for _ in range(episodes):
        env = ToyEnv(task, _sample_answers(task, rng))
        state = env.reset()
        while True:
            key_state = (tuple(state.mask), tuple(state.values))
            legal = legal_ids(state)
            if rng.random() < epsilon:
                action = legal[rng.randrange(len(legal))]
            else:
                action = _greedy_action(q, key_state, legal)
            if action in _ASK_IDS:
                item = action - ID_ASK_1 + 1
                state, reward, done, _ = env.step(state, ASK_ITEM, item=item)
                asks += 1
            else:
                state, reward, done, _ = env.step(
                    state, STOP_POS if action == ID_STOP_POS else STOP_NEG
                )
            if done:
                target = reward
            else:
                nxt_key = (tuple(state.mask), tuple(state.values))
                target = reward + _max_q(q, nxt_key, legal_ids(state))
            visit_key = (key_state, action)
            visits[visit_key] = visits.get(visit_key, 0) + 1
            alpha = 1.0 / visits[visit_key]
            q[visit_key] = q.get(visit_key, 0.0) + alpha * (target - q.get(visit_key, 0.0))
            if done:
                break
    return {
        "q": q,
        "episodes": int(episodes),
        "asks": int(asks),
        "epsilon": float(epsilon),
        "states_seen": len({k[0] for k in q}),
    }


def policy_from_q(q: dict):
    def policy(state: VisibleState):
        key = (tuple(state.mask), tuple(state.values))
        action = _greedy_action(q, key, legal_ids(state))
        if action in _ASK_IDS:
            return ASK_ITEM, action - ID_ASK_1 + 1
        return (STOP_POS if action == ID_STOP_POS else STOP_NEG), None

    return policy


def run_batch(
    *,
    seeds: Sequence[int] = PRESET_SEEDS,
    episodes_per_task: int = 10_000,
    task_names: Sequence[str] = (TASK_XOR, TASK_CONTROL),
    wall_seconds: float = MAX_WALL_SECONDS,
) -> dict:
    """Train on every (seed, task) pair inside the frozen global caps."""
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ToyActionError("at least one seed is required")
    episodes_total = episodes_per_task * len(task_names) * len(seeds)
    if episodes_total > MAX_EPISODES_TOTAL:
        raise ToyActionError(
            f"{episodes_total} episodes exceed the frozen cap {MAX_EPISODES_TOTAL}"
        )
    if wall_seconds > MAX_WALL_SECONDS:
        raise ToyActionError("wall_seconds exceeds the frozen cap")

    started = time.monotonic()
    cells: list[dict] = []
    tables: list[dict] = []
    asks_total = 0
    completed = True
    for seed in seeds:
        order = permutation_for_seed(seed)
        for name in task_names:
            if time.monotonic() - started > wall_seconds:
                completed = False
                break
            base = TASK_BY_NAME[name]
            task = permute_task(base, order)
            trained = train_task(task, episodes=episodes_per_task, seed=seed)
            asks_total += trained["asks"]
            if asks_total > MAX_ASKS_TOTAL:
                raise ToyActionError("ASK cap exceeded")
            frozen = evaluate_policy(task, policy_from_q(trained["q"]))
            optimal = exact_value(task)
            one_step = one_step_value(task)
            tables.append(
                {
                    "seed": seed,
                    "task": name,
                    "order": list(order),
                    "rows": [
                        {
                            "mask": list(key[0]),
                            "values": list(key[1]),
                            "action": int(action),
                            "q": float(value),
                        }
                        for (key, action), value in sorted(trained["q"].items())
                    ],
                }
            )
            cells.append(
                {
                    "seed": seed,
                    "task": name,
                    "order": list(order),
                    "episodes": trained["episodes"],
                    "asks": trained["asks"],
                    "states_seen": trained["states_seen"],
                    "value": frozen["value"],
                    "error_rate": frozen["error_rate"],
                    "mean_asks": frozen["mean_asks"],
                    "exact_value": optimal,
                    "one_step_value": one_step,
                    "regret": frozen["value"] - optimal,
                }
            )
        if not completed:
            break
    elapsed = time.monotonic() - started
    return {
        "completed": bool(completed and len(cells) == len(seeds) * len(task_names)),
        "elapsed_seconds": float(elapsed),
        "episodes_total": int(sum(c["episodes"] for c in cells)),
        "asks_total": int(asks_total),
        "caps": {
            "episodes": MAX_EPISODES_TOTAL,
            "asks": MAX_ASKS_TOTAL,
            "wall_seconds": MAX_WALL_SECONDS,
        },
        "cells": cells,
        "q_tables": tables,
    }
