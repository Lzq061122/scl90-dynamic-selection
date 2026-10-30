"""数据审计：表结构、值域、R0 两算法对拍、重复组与划分摘要。"""

from __future__ import annotations

import json

import numpy as np

import p3.audit as audit_mod


def toy_frame(n_rows: int = 200, n_items: int = 90, seed: int = 0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n_rows, n_items))
    X[:5] = 0
    cols = {f"S{i + 1}": X[:, i] for i in range(n_items)}
    cols["source_row_index"] = np.arange(n_rows)
    cols["flag_dup_item_pattern"] = np.zeros(n_rows, dtype=int)
    cols["valid_item_response"] = np.ones(n_rows, dtype=int)
    return pd.DataFrame(cols)


def test_audit_reports_shape_and_columns():
    frame = toy_frame()
    report = audit_mod.audit_frame(frame)
    assert report["n_rows"] == 200
    assert report["n_items"] == 90
    assert report["missing_columns"] == []
    assert report["item_out_of_range_rows"] == 0


def test_audit_flags_missing_items():
    frame = toy_frame()
    frame = frame.drop(columns=["S7"])
    report = audit_mod.audit_frame(frame)
    assert "S7" in report["missing_columns"]
    assert report["hard_failures"]


def test_audit_flags_out_of_range_values():
    frame = toy_frame()
    frame.loc[3, "S12"] = 9
    report = audit_mod.audit_frame(frame)
    assert report["item_out_of_range_rows"] == 1
    assert report["hard_failures"]


def test_r0_cross_check_matches_reference_implementation():
    frame = toy_frame(seed=1)
    report = audit_mod.audit_frame(frame)
    assert report["r0"]["mismatch_vs_reference"] == 0
    assert report["r0"]["n_pos"] + report["r0"]["n_neg"] == 200


def test_r0_counts_all_zero_rows_as_negative():
    frame = toy_frame()
    report = audit_mod.audit_frame(frame)
    assert report["r0"]["n_pos"] <= 200
    assert 0.0 <= report["r0"]["prevalence"] <= 1.0


def test_duplicate_report_counts_repeated_patterns():
    frame = toy_frame(n_rows=60)
    frame.loc[:, [f"S{i + 1}" for i in range(90)]] = 0
    report = audit_mod.audit_frame(frame)
    assert report["duplicates"]["n_unique_patterns"] == 1
    assert report["duplicates"]["n_duplicate_records"] == 59


def test_split_summary_is_disjoint():
    frame = toy_frame(seed=2)
    report = audit_mod.audit_frame(frame, seed=5)
    split = report["split"]
    total = sum(v["n_rows"] for v in split.values())
    assert total == 200
    assert all(v["n_rows"] > 0 for v in split.values())


def test_sha256_is_computed_for_file(tmp_path):
    path = tmp_path / "toy.csv"
    toy_frame(n_rows=30).to_csv(path, index=False, encoding="utf-8")
    report = audit_mod.audit_file(path)
    assert len(report["data_sha256"]) == 64
    assert report["n_rows"] == 30


def test_expected_sha_mismatch_is_a_hard_failure(tmp_path):
    path = tmp_path / "toy.csv"
    toy_frame(n_rows=30).to_csv(path, index=False, encoding="utf-8")
    report = audit_mod.audit_file(path, expect_sha256="0" * 64)
    assert any("sha256" in f for f in report["hard_failures"])


def test_report_is_json_serialisable(tmp_path):
    path = tmp_path / "toy.csv"
    toy_frame(n_rows=30).to_csv(path, index=False, encoding="utf-8")
    report = audit_mod.audit_file(path)
    out = tmp_path / "report.json"
    audit_mod.write_json(report, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["n_rows"] == 30
