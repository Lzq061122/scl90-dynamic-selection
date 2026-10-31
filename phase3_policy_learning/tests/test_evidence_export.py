"""Evidence export must be optional, additive and self-consistent."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from p3 import paired
from p3.smoke import run_smoke


def synthetic(n: int = 300, seed: int = 11):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 90))
    score = (X[:, :6] >= 1).sum(axis=1)
    y = (score >= 3).astype(np.int64)
    return X, y


def separable(n: int = 300, seed: int = 11):
    """A sample where the first item alone decides the label."""

    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 90))
    return X, (X[:, 0] == 1).astype(np.int64)


def kwargs(**overrides):
    base = dict(
        seed=20261030,
        max_subjects=16,
        max_episodes=200,
        max_asks=5000,
        wall_seconds=600.0,
        budget=8,
        model_params={"max_iter": 30},
        greedy_steps=3,
        min_recall=0.5,
        min_specificity=0.5,
    )
    base.update(overrides)
    return base


def test_evidence_directory_is_created_and_never_overwritten(tmp_path):
    X, y = synthetic()
    target = tmp_path / "run"
    run_smoke(X, y, evidence_dir=target, **kwargs())
    assert (target / "model.pkl").is_file()
    assert (target / "meta.json").is_file()
    assert (target / "per_person.jsonl").is_file()

    with pytest.raises(FileExistsError):
        run_smoke(X, y, evidence_dir=target, **kwargs())


def test_model_and_meta_are_written_before_any_policy_runs(tmp_path):
    X, y = synthetic()
    target = tmp_path / "run"
    report = run_smoke(X, y, evidence_dir=target, evidence_meta={"data_sha256": "abc"}, **kwargs())

    with (target / "model.pkl").open("rb") as fh:
        payload = pickle.load(fh)
    model = payload["model"]
    assert model is not None
    assert model.prior == payload["prior"]
    assert model.params() == payload["params"]
    assert payload["params_hash"] == report["config"]["model_params_hash"]
    assert len(payload["params_hash"]) == 64

    meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
    assert meta["data_sha256"] == "abc"
    assert meta["split"]["n_rows"] == len(X)
    assert set(meta["split"]) >= {"fit", "inner", "eval"}
    for part in ("fit", "inner", "eval"):
        assert len(meta["split"][part]["index_sha256"]) == 64
    assert meta["model"]["params_hash"] == payload["params_hash"]
    assert meta["model"]["prior"] == payload["prior"]
    assert meta["config"]["seed"] == 20261030


def test_per_person_rows_rebuild_the_reported_aggregates(tmp_path):
    X, y = synthetic()
    target = tmp_path / "run"
    report = run_smoke(X, y, evidence_dir=target, **kwargs())

    rows = [json.loads(line) for line in (target / "per_person.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows
    by_policy: dict[str, list[dict]] = {}
    for row in rows:
        by_policy.setdefault(row["policy"], []).append(row)

    reported = {row["policy"]: row for row in report["results"]}
    for name, records in by_policy.items():
        if name not in reported:
            continue
        assert len(records) == reported[name]["n_episodes"]
        done = [r for r in records if r["complete"]]
        tp = sum(1 for r in done if r["label"] == 1 and r["pred"] == 1)
        fn = sum(1 for r in done if r["label"] == 1 and r["pred"] == 0)
        tn = sum(1 for r in done if r["label"] == 0 and r["pred"] == 0)
        fp = sum(1 for r in done if r["label"] == 0 and r["pred"] == 1)
        assert (tp, fn, tn, fp) == (
            reported[name]["tp"],
            reported[name]["fn"],
            reported[name]["tn"],
            reported[name]["fp"],
        )
        assert sum(r["asks"] for r in done) == reported[name]["total_asks"]


def test_the_switch_does_not_change_any_result(tmp_path):
    X, y = synthetic()
    plain = run_smoke(X, y, **kwargs())
    target = tmp_path / "run"
    with_evidence = run_smoke(X, y, evidence_dir=target, **kwargs())

    assert plain["results"] == with_evidence["results"]
    assert plain["stop_selection"] == with_evidence["stop_selection"]
    assert plain["limits"]["asks_used"] == with_evidence["limits"]["asks_used"]
    assert plain["limits"]["predicted_reveals"] == with_evidence["limits"]["predicted_reveals"]
    assert plain["limits"]["stopped_by"] == with_evidence["limits"]["stopped_by"]


def test_paired_input_can_be_loaded_by_the_paired_module(tmp_path):
    X, y = separable()
    target = tmp_path / "run"
    report = run_smoke(X, y, evidence_dir=target, **kwargs())
    path = target / "paired_input.json"
    assert path.is_file(), f"missing paired input; skipped={report['limits']['skipped_policies']}"

    rows = paired.load_evidence(path)
    aggregate = paired.aggregate(rows)
    reported = {row["policy"]: row for row in report["results"]}
    for key, name in (("eig", "eig"), ("fixed_auc", "fixed_auc")):
        assert aggregate[key]["tp"] == reported[name]["tp"]
        assert aggregate[key]["fn"] == reported[name]["fn"]
        assert aggregate[key]["tn"] == reported[name]["tn"]
        assert aggregate[key]["fp"] == reported[name]["fp"]
        assert aggregate[key]["total_asks"] == reported[name]["total_asks"]
