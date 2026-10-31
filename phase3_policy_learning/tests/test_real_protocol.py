"""Prepare-only checks for the real training protocol and the asset inventory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from p3.real_protocol import (
    CANDIDATES,
    TOTAL_EPISODES,
    TOTAL_UPDATES,
    ProtocolError,
    asset_inventory,
    protocol_payload,
    validate_protocol,
)


def test_two_candidates_stay_within_the_total_envelope() -> None:
    payload = protocol_payload()
    assert len(payload["candidates"]) == 2
    assert payload["totals"]["max_episodes"] == TOTAL_EPISODES
    assert payload["totals"]["max_updates"] == TOTAL_UPDATES
    assert sum(c["max_episodes"] for c in payload["candidates"]) == TOTAL_EPISODES
    assert sum(c["max_asks"] for c in payload["candidates"]) == 400_000
    assert sum(c["max_transitions"] for c in payload["candidates"]) == 410_000
    assert sum(c["max_updates"] for c in payload["candidates"]) == TOTAL_UPDATES
    assert payload["training_authorized"] is False
    assert payload["status"] == "pending approval; not executable"


def test_candidates_share_the_frozen_network_and_lambdas() -> None:
    payload = protocol_payload()
    arms = [tuple(c["lambda"]) for c in payload["candidates"]]
    assert arms == [(40.0, 10.0), (80.0, 10.0)]
    for candidate in payload["candidates"]:
        assert candidate["network"] == [180, 64, 92]
        assert candidate["optimizer"]["learning_rate"] == 1e-3
        assert candidate["optimizer"]["batch_size"] == 64
        assert candidate["optimizer"]["target_sync_every"] == 500
        assert candidate["optimizer"]["gradient_every"] == 4


def test_a_candidate_cannot_exceed_the_shared_envelope() -> None:
    payload = protocol_payload()
    payload["candidates"][0]["max_episodes"] = TOTAL_EPISODES
    with pytest.raises(ProtocolError):
        validate_protocol(payload)


def test_authorised_training_is_refused_by_the_validator() -> None:
    payload = protocol_payload()
    payload["training_authorized"] = True
    with pytest.raises(ProtocolError):
        validate_protocol(payload)


def test_inventory_marks_present_missing_and_not_applicable(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "evidence").mkdir(parents=True)
    (run / "report.json").write_text(
        json.dumps(
            {"limits": {"skipped_policies": ["eig", "fixed_balanced", "dynamic_greedy"]}}
        ),
        encoding="utf-8",
    )
    (run / "evidence" / "meta.json").write_text(json.dumps({"split": {}}), encoding="utf-8")
    (run / "evidence" / "model.pkl").write_bytes(b"\x80\x02}")

    inventory = asset_inventory(run)
    by_name = {item["name"]: item for item in inventory["items"]}
    assert by_name["report.json"]["status"] == "present"
    assert by_name["report.json"]["sha256"] is not None
    assert by_name["evidence/model.pkl"]["status"] == "present"
    assert by_name["evidence/per_person.jsonl"]["status"] == "missing"
    assert by_name["q_diagnostics"]["status"] == "not_applicable"
    assert by_name["fixed_balanced"]["status"] == "not_applicable"
    assert by_name["fixed_balanced"]["note"]
    assert by_name["dynamic_greedy"]["status"] == "not_applicable"
    assert inventory["skipped_policies"] == ["eig", "fixed_balanced", "dynamic_greedy"]
