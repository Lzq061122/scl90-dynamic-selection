"""Prepare-only description of the two real training candidates.

Nothing here trains.  The payload is what a future authorisation would have to
approve verbatim: fixed network, fixed optimiser settings, two lambda arms, and
a shared resource envelope that the two candidates may not exceed together.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from p3.approx import (
    ADAM_BETAS,
    GRADIENT_EVERY,
    HIDDEN,
    LEARNING_RATE,
    N_ACTIONS,
    REPLAY_CAPACITY,
    STATE_DIM,
    TARGET_SYNC_EVERY,
)
from p3.real_adapter import BUDGET

CANDIDATE_EPISODES = 5_000
CANDIDATE_ASKS = 200_000
CANDIDATE_TRANSITIONS = 205_000
CANDIDATE_UPDATES = 25_000
TOTAL_EPISODES = 2 * CANDIDATE_EPISODES
TOTAL_ASKS = 2 * CANDIDATE_ASKS
TOTAL_TRANSITIONS = 2 * CANDIDATE_TRANSITIONS
TOTAL_UPDATES = 2 * CANDIDATE_UPDATES

ARMS = ((40.0, 10.0), (80.0, 10.0))
CANDIDATES = ARMS

ASSET_ITEMS = (
    "report.json",
    "results.csv",
    "evidence/meta.json",
    "evidence/model.pkl",
    "evidence/per_person.jsonl",
    "evidence/summary.json",
)


class ProtocolError(ValueError):
    """Raised when a prepared protocol would exceed its own envelope."""


def _candidate(index: int, arm: tuple[float, float]) -> dict:
    return {
        "name": f"candidate-{index}",
        "lambda": list(arm),
        "budget": BUDGET,
        "max_episodes": CANDIDATE_EPISODES,
        "max_asks": CANDIDATE_ASKS,
        "max_transitions": CANDIDATE_TRANSITIONS,
        "max_updates": CANDIDATE_UPDATES,
        "network": [STATE_DIM, HIDDEN, N_ACTIONS],
        "optimizer": {
            "learning_rate": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "batch_size": 64,
            "replay_capacity": REPLAY_CAPACITY,
            "gradient_every": GRADIENT_EVERY,
            "target_sync_every": TARGET_SYNC_EVERY,
        },
        "executable": False,
    }


def protocol_payload(*, split_seed: int = 20261031, train_seed: int = 20261101) -> dict:
    candidates = [_candidate(i, arm) for i, arm in enumerate(ARMS, start=1)]
    return {
        "label": "real training protocol (prepare only)",
        "status": "pending approval; not executable",
        "training_authorized": False,
        "split_seed": split_seed,
        "train_seed": train_seed,
        "state_encoding": "[mask_90, masked_score_90 / 4]",
        "actions": "90 ASK + STOP_POS(90) + STOP_NEG(91)",
        "candidates": candidates,
        "totals": {
            "max_episodes": TOTAL_EPISODES,
            "max_asks": TOTAL_ASKS,
            "max_transitions": TOTAL_TRANSITIONS,
            "max_updates": TOTAL_UPDATES,
        },
        "data_boundary": {
            "fit_partition_only": True,
            "inner_used_once_for_selection": True,
            "outer_used_after_locking_only": True,
            "outer_test_used": False,
        },
        "guards": {
            "default_refuses_real_training": True,
            "requires_explicit_authorisation": True,
            "persist_every_replay_step": True,
        },
    }


def validate_protocol(payload: dict) -> dict:
    if payload.get("training_authorized") is not False:
        raise ProtocolError("prepared protocol must keep training_authorized false")
    candidates = payload.get("candidates") or []
    if len(candidates) != len(ARMS):
        raise ProtocolError(f"expected {len(ARMS)} candidates, got {len(candidates)}")
    totals = payload.get("totals") or {}
    for key, limit in (
        ("max_episodes", TOTAL_EPISODES),
        ("max_asks", TOTAL_ASKS),
        ("max_transitions", TOTAL_TRANSITIONS),
        ("max_updates", TOTAL_UPDATES),
    ):
        used = sum(int(c[key]) for c in candidates)
        if used > limit or int(totals.get(key, -1)) != limit:
            raise ProtocolError(f"{key}: candidates use {used}, envelope is {limit}")
    for candidate in candidates:
        if candidate.get("executable") is not False:
            raise ProtocolError(f"{candidate['name']} must be non-executable")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset_inventory(run_dir: Path) -> dict:
    """Describe which second-split assets exist; never creates or moves any."""
    run_dir = Path(run_dir)
    items: list[dict] = []
    for name in ASSET_ITEMS:
        path = run_dir / name
        if path.is_file():
            items.append(
                {
                    "name": name,
                    "status": "present",
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "note": "read-only reuse",
                }
            )
        else:
            items.append(
                {
                    "name": name,
                    "status": "missing",
                    "bytes": None,
                    "sha256": None,
                    "note": "not produced by the frozen run",
                }
            )

    skipped = []
    report = run_dir / "report.json"
    if report.is_file():
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
            skipped = [str(name) for name in payload.get("skipped_policies", [])]
        except json.JSONDecodeError:
            skipped = []

    for name, note in (
        ("q_diagnostics", "produced by a separate q probe run, not stored here"),
        ("fixed_balanced", "no feasible stop configuration in this split"),
        ("dynamic_greedy", "no feasible stop configuration in this split"),
    ):
        if name in skipped:
            status = "not_applicable"
        elif name == "q_diagnostics":
            status = "not_applicable"
        else:
            status = "not_applicable"
        items.append(
            {
                "name": name,
                "status": status,
                "bytes": None,
                "sha256": None,
                "note": note,
            }
        )
    return {"run_dir": str(run_dir), "items": items, "skipped_policies": skipped}
