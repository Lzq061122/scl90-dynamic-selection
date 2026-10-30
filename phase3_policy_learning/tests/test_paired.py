from __future__ import annotations

import hashlib
import json

import pytest

from p3 import paired


def _row(subject, group, label, pred_eig, asks_eig, pred_auc, asks_auc):
    return paired.PairedRow(
        subject=subject,
        group=group,
        label=label,
        pred_a=pred_eig,
        asks_a=asks_eig,
        pred_b=pred_auc,
        asks_b=asks_auc,
    )


def _toy_rows():
    return [
        _row("s1", "g1", 1, 1, 5, 1, 4),
        _row("s2", "g1", 1, 1, 3, 1, 2),
        _row("s3", "g2", 0, 0, 6, 1, 5),
    ]


def test_load_evidence_rejects_unaligned_ids(tmp_path):
    good = {
        "method_a": "eig",
        "method_b": "fixed_auc",
        "rows": [
            {"subject": "s1", "group": "g1", "label": 1, "pred_a": 1, "asks_a": 5, "pred_b": 1, "asks_b": 4},
        ],
    }
    path = tmp_path / "ok.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    assert len(paired.load_evidence(path)) == 1

    bad = json.loads(json.dumps(good))
    bad["rows"][0]["asks_b"] = None
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(paired.EvidenceError):
        paired.load_evidence(bad_path)


def test_load_evidence_requires_one_row_per_subject(tmp_path):
    payload = {
        "method_a": "eig",
        "method_b": "fixed_auc",
        "rows": [
            {"subject": "s1", "group": "g1", "label": 1, "pred_a": 1, "asks_a": 5, "pred_b": 1, "asks_b": 4},
            {"subject": "s1", "group": "g1", "label": 1, "pred_a": 1, "asks_a": 6, "pred_b": 1, "asks_b": 4},
        ],
    }
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(paired.EvidenceError):
        paired.load_evidence(path)


def test_aggregate_matches_a_hand_counted_table():
    table = paired.aggregate(_toy_rows())
    assert table["eig"]["tp"] == 2
    assert table["eig"]["fn"] == 0
    assert table["eig"]["tn"] == 1
    assert table["eig"]["fp"] == 0
    assert table["fixed_auc"]["tn"] == 0
    assert table["fixed_auc"]["fp"] == 1
    assert table["eig"]["total_asks"] == 14
    assert table["fixed_auc"]["total_asks"] == 11
    assert table["delta"]["recall"] == pytest.approx(0.0)
    assert table["delta"]["specificity"] == pytest.approx(1.0)
    assert table["delta"]["mean_asks"] == pytest.approx(1.0)


def test_check_against_frozen_report_rejects_mismatch():
    rows = _toy_rows()
    paired.check_against_frozen(
        rows,
        expected_a=(2, 0, 1, 0, 14),
        expected_b=(2, 0, 0, 1, 11),
    )
    with pytest.raises(paired.EvidenceError):
        paired.check_against_frozen(
            rows,
            expected_a=(2, 1, 1, 0, 14),
            expected_b=(2, 0, 0, 1, 11),
        )


def test_groups_are_resampled_as_units():
    rows = _toy_rows()
    result = paired.group_bootstrap(rows, draws=200, seed=11)
    # g1 has two positives and g2 one negative; every draw must stay within the
    # original group composition, so the ratio of asks is invariant.
    for value in result["draw_values"]["delta_asks"]:
        assert value == pytest.approx(1.0)
    assert result["draw_values"]["delta_recall"] == [0.0] * 200


def test_identical_methods_give_zero_width_intervals():
    rows = [
        _row("s1", "g1", 1, 1, 5, 1, 5),
        _row("s2", "g2", 0, 0, 6, 0, 6),
    ]
    result = paired.group_bootstrap(rows, draws=100, seed=3)
    for name in ("delta_asks", "delta_recall", "delta_specificity"):
        low, high = result["intervals"][name]
        assert low == pytest.approx(0.0)
        assert high == pytest.approx(0.0)


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    rows = _toy_rows()
    first = paired.group_bootstrap(rows, draws=50, seed=20261031)
    second = paired.group_bootstrap(rows, draws=50, seed=20261031)
    assert first["intervals"] == second["intervals"]
    third = paired.group_bootstrap(rows, draws=50, seed=20261032)
    assert third["intervals"]["delta_asks"][0] >= first["intervals"]["delta_asks"][0] - 1e-12


def test_draw_without_both_classes_is_invalid_not_zero():
    rows = [
        _row("s1", "g1", 1, 1, 5, 1, 4),
        _row("s2", "g2", 1, 1, 6, 1, 5),
    ]
    result = paired.group_bootstrap(rows, draws=10, seed=5)
    assert result["draws_valid"] == 0
    assert result["draws_invalid"] == 10
    assert result["intervals"]["delta_recall"] == [None, None]


def test_mixed_label_groups_are_reported_and_never_split():
    rows = [
        _row("s1", "g1", 1, 1, 5, 1, 4),
        _row("s2", "g1", 0, 0, 6, 1, 5),
        _row("s3", "g2", 1, 1, 3, 1, 3),
        _row("s4", "g3", 0, 0, 4, 0, 4),
    ]
    result = paired.group_bootstrap(rows, draws=20, seed=7)
    assert result["groups"]["n_mixed_label_groups"] == 1
    assert result["grouping"] == "group"
    assert result["stratified"] is False


def test_individual_bootstrap_is_reported_as_sensitivity_only():
    rows = _toy_rows()
    result = paired.group_bootstrap(rows, draws=30, seed=9, individual_sensitivity=True)
    sens = result["individual_sensitivity"]
    assert sens["units"] == "subject"
    assert set(sens["intervals"]) == set(result["intervals"])
    assert result["units"] == "group"


def test_evidence_hash_is_unchanged_after_analysis(tmp_path):
    path = tmp_path / "evidence.json"
    payload = {
        "method_a": "eig",
        "method_b": "fixed_auc",
        "rows": [
            {"subject": "s1", "group": "g1", "label": 1, "pred_a": 1, "asks_a": 5, "pred_b": 1, "asks_b": 4},
            {"subject": "s2", "group": "g2", "label": 0, "pred_a": 0, "asks_a": 6, "pred_b": 1, "asks_b": 5},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = paired.load_evidence(path)
    paired.group_bootstrap(rows, draws=20, seed=1)
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    assert before == after


def test_missing_class_in_full_sample_is_reported_not_estimated():
    rows = [
        _row("s1", "g1", 1, 1, 5, 1, 4),
        _row("s2", "g2", 1, 1, 6, 1, 5),
    ]
    table = paired.aggregate(rows)
    assert table["eig"]["specificity"] is None
    assert table["delta"]["specificity"] is None
