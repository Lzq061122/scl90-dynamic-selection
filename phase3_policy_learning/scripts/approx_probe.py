"""Bounded synthetic probe for the 90-item function-approximation entry.

This script never reads the questionnaire.  It fills the three-item toy tasks into
the 90-item encoding, masks the other 87 ASK actions, and checks that the entry's
encoding / action mask / TD update / target sync / checkpoint path work end to end.
Real questionnaire training is refused: there is no flag that enables it.

    .venv-approx/Scripts/python.exe phase3_policy_learning/scripts/approx_probe.py \
        --out-dir phase3_policy_learning/outputs/approx-probe --episodes 5000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

_PHASE3 = Path(__file__).resolve().parents[1]
_REPO = _PHASE3.parent
for _path in (_PHASE3 / "src", _REPO / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from p3 import approx, toy  # noqa: E402
from p3.state import VisibleState  # noqa: E402

TASKS = (toy.TASK_XOR_SPEC, toy.TASK_CONTROL_SPEC)
ACTION_ASK = toy.ASK_ITEM


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pad_state(state: VisibleState, n_items: int = 90) -> VisibleState:
    """Put the toy state into the 90-item slots; the remaining items stay unanswered."""
    mask = list(state.mask) + [0] * (n_items - len(state.mask))
    values = list(state.values) + [-1] * (n_items - len(state.values))
    return VisibleState(mask=tuple(mask), values=tuple(values), n_answered=state.n_answered)


def encode_action(action_id: int, n_items: int) -> tuple[str, int | None]:
    if action_id < n_items:
        return ACTION_ASK, action_id + 1
    if action_id == approx.ID_STOP_POS:
        return toy.STOP_POS, None
    return toy.STOP_NEG, None


def probe_checks() -> dict:
    """The four entry-level invariants, each computed on a fresh agent."""
    zero = approx.encode_state(pad_state(_empty(3, {1: 0})))
    none = approx.encode_state(pad_state(_empty(3, {})))
    zero_vs_unanswered = not np.array_equal(zero, none) and zero[0] == 1.0 and none[0] == 0.0

    agent = approx.ApproxAgent(seed=101)
    with torch.no_grad():
        for layer in (agent.online.fc1, agent.online.fc2):
            layer.weight.zero_()
        agent.online.fc1.bias.zero_()
        agent.online.fc2.bias.zero_()
        agent.online.fc2.bias[2] = 1e6  # item 3 is answered, so it is illegal
        agent.target.load_state_dict(agent.online.state_dict())
    state = pad_state(_empty(3, {3: 1}))
    mask = approx.action_mask(state, allowed_items=(1, 2, 3), budget=3)
    rng = np.random.default_rng(7)
    picks = {agent.select(approx.encode_state(state), mask, epsilon=0.0, rng=rng) for _ in range(4)}
    illegal_blocked = mask[2] == False and picks == {0}  # noqa: E712

    path = Path(__file__).with_name("_probe_checkpoint.pt")
    agent.save(path)
    restored = approx.ApproxAgent.load(path)
    encoded = approx.encode_state(state)
    roundtrip = bool(np.allclose(restored.q_values(encoded), agent.q_values(encoded)))
    path.unlink(missing_ok=True)

    target_no_grad = all(p.requires_grad is False for p in agent.target.parameters())
    return {
        "zero_vs_unanswered_encoding": bool(zero_vs_unanswered),
        "illegal_action_blocked": bool(illegal_blocked),
        "checkpoint_roundtrip": roundtrip,
        "target_has_no_grad": bool(target_no_grad),
    }


def _empty(n_items: int, answers: dict[int, int]) -> VisibleState:
    mask = [0] * n_items
    values = [-1] * n_items
    for item, value in answers.items():
        mask[item - 1] = 1
        values[item - 1] = value
    return VisibleState(mask=tuple(mask), values=tuple(values), n_answered=len(answers))


def train_cell(task, seed: int, episodes: int, budget: approx.Budget, out_dir: Path) -> dict:
    n_items = task.n_items
    rng_np = np.random.default_rng(seed)
    trainer = random.Random(seed * 1000 + n_items)
    agent = approx.ApproxAgent(seed=seed)
    started = time.monotonic()
    asks_before = budget.asks
    gradients_before = budget.gradients
    done_episodes = 0
    q_low, q_high = 0.0, 0.0
    finite = True
    stopped = None

    for episode in range(episodes):
        if not budget.check():
            stopped = budget.stopped_by
            break
        answers = toy._sample_answers(task, trainer)
        env = toy.ToyEnv(task, answers)
        state = env.reset()
        budget.charge_episode()
        done_episodes += 1
        epsilon = approx.epsilon_at(episode)
        while True:
            padded = pad_state(state)
            encoded = approx.encode_state(padded)
            mask = approx.action_mask(padded, allowed_items=tuple(range(1, n_items + 1)), budget=n_items)
            action = agent.select(encoded, mask, epsilon=epsilon, rng=rng_np)
            kind, item = encode_action(action, n_items)
            nxt, reward, done, _info = env.step(state, kind, item)
            if kind == ACTION_ASK:
                budget.charge_ask()
            next_padded = pad_state(nxt)
            next_mask = approx.action_mask(
                next_padded, allowed_items=tuple(range(1, n_items + 1)), budget=n_items
            )
            agent.remember(
                approx.Transition(
                    state=encoded,
                    action=action,
                    reward=float(reward),
                    next_state=approx.encode_state(next_padded),
                    done=bool(done),
                    next_mask=next_mask,
                )
            )
            agent.maybe_update(budget)
            state = nxt
            if done:
                break
            if not budget.check():
                stopped = budget.stopped_by
                break
        q = agent.q_values(approx.encode_state(pad_state(state)))
        q_low = min(q_low, float(q.min()))
        q_high = max(q_high, float(q.max()))
        if not np.isfinite(q).all():
            finite = False
        if stopped is not None:
            break

    checkpoint = out_dir / f"agent-seed{seed}-{task.name}.pt"
    agent.save(checkpoint, extra={"task": task.name, "seed": seed})
    return {
        "task": task.name,
        "seed": seed,
        "episodes": done_episodes,
        "asks": int(budget.asks - asks_before),
        "gradients": int(budget.gradients - gradients_before),
        "syncs": int(agent.syncs),
        "transitions": int(agent.transitions),
        "seconds": round(time.monotonic() - started, 3),
        "final_epsilon": round(float(approx.epsilon_at(max(done_episodes - 1, 0))), 6),
        "q_min": round(q_low, 6),
        "q_max": round(q_high, 6),
        "parameters_finite": bool(finite),
        "stopped_by": stopped,
        "checkpoint": checkpoint.name,
        "parameter_fingerprint": agent.parameter_fingerprint(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="bounded synthetic probe for the 90-item Q entry")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--episodes", type=int, default=approx.PROBE_MAX_EPISODES)
    parser.add_argument("--asks", type=int, default=approx.PROBE_MAX_ASKS)
    parser.add_argument("--wall-seconds", type=float, default=approx.PROBE_WALL_SECONDS)
    parser.add_argument(
        "--real-input",
        action="store_true",
        help="refused: questionnaire training is not authorized for this round",
    )
    args = parser.parse_args(argv)

    if args.real_input:
        print(
            "refusing real questionnaire training: not authorized for this round; "
            "only the bounded synthetic probe is allowed",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"refusing to overwrite {out_dir}", file=sys.stderr)
        return 2
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    if not seeds:
        print("no seeds", file=sys.stderr)
        return 2
    if args.episodes > approx.PROBE_MAX_EPISODES:
        print(f"episodes above the frozen probe cap {approx.PROBE_MAX_EPISODES}", file=sys.stderr)
        return 2
    if args.asks > approx.PROBE_MAX_ASKS:
        print(f"asks above the frozen probe cap {approx.PROBE_MAX_ASKS}", file=sys.stderr)
        return 2
    if args.wall_seconds > approx.PROBE_WALL_SECONDS:
        print("wall clock above the frozen probe cap", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True)

    budget = approx.Budget(
        max_episodes=args.episodes, max_asks=args.asks, wall_seconds=args.wall_seconds
    )
    per_cell = max(1, args.episodes // (len(seeds) * len(TASKS)))
    cells = []
    for seed in seeds:
        for task in TASKS:
            cells.append(train_cell(task, seed, per_cell, budget, out_dir))
            if not budget.check():
                break
        if not budget.check():
            break

    checks = probe_checks()
    manifest = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "source_sha256": {
            "approx.py": _sha256(_PHASE3 / "src" / "p3" / "approx.py"),
            "toy.py": _sha256(_PHASE3 / "src" / "p3" / "toy.py"),
            "approx_probe.py": _sha256(Path(__file__)),
        },
        "config": {
            "state_dim": approx.STATE_DIM,
            "hidden": approx.HIDDEN,
            "n_actions": approx.N_ACTIONS,
            "learning_rate": approx.LEARNING_RATE,
            "gamma": 1.0,
            "batch_size": 64,
            "replay_capacity": approx.REPLAY_CAPACITY,
            "gradient_every": approx.GRADIENT_EVERY,
            "sync_every": approx.TARGET_SYNC_EVERY,
            "epsilon": [approx.EPSILON_START, approx.EPSILON_END, approx.EPSILON_DECAY_EPISODES],
            "episodes_per_cell": per_cell,
            "device": "cpu",
        },
        "budget": {
            "max_episodes": args.episodes,
            "max_asks": args.asks,
            "wall_seconds": args.wall_seconds,
            "episodes_used": budget.episodes,
            "asks_used": budget.asks,
            "gradients": budget.gradients,
            "elapsed_seconds": round(budget.elapsed(), 3),
            "stopped_by": budget.stopped_by,
        },
        "scope": "synthetic only; no questionnaire data was read",
        "real_input_authorized": False,
    }
    report = {"manifest": manifest, "checks": checks, "cells": cells}
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"[approx] cells={len(cells)} episodes={budget.episodes} asks={budget.asks} "
        f"gradients={budget.gradients} stopped_by={budget.stopped_by} "
        f"checks={sum(1 for v in checks.values() if v)}/{len(checks)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
