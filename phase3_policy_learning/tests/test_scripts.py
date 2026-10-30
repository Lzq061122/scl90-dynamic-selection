"""三个 CLI 入口的端到端行为。"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PHASE3 = Path(__file__).resolve().parents[1]
SCRIPTS = PHASE3 / "scripts"
REPO = PHASE3.parent


def load_script(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_frame(path: Path, n_rows: int = 300, seed: int = 0, drop_item: str | None = None):
    rng = np.random.default_rng(seed)
    half = n_rows // 2
    low = rng.integers(0, 1, size=(half, 90))
    high = rng.integers(3, 5, size=(n_rows - half, 90))
    X = np.vstack([low, high])
    rng.shuffle(X, axis=0)
    cols = {f"S{i + 1}": X[:, i] for i in range(90)}
    cols["source_row_index"] = np.arange(n_rows)
    frame = pd.DataFrame(cols)
    if drop_item:
        frame = frame.drop(columns=[drop_item])
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_audit_script_writes_report(tmp_path):
    data = write_frame(tmp_path / "data.csv")
    out = tmp_path / "audit.json"
    module = load_script("audit_data")
    code = module.main(["--data", str(data), "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_rows"] == 300
    assert report["hard_failures"] == []
    assert len(report["data_sha256"]) == 64


def test_audit_script_fails_on_missing_column(tmp_path):
    data = write_frame(tmp_path / "data.csv", drop_item="S33")
    out = tmp_path / "audit.json"
    module = load_script("audit_data")
    assert module.main(["--data", str(data), "--out", str(out)]) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert "S33" in report["missing_columns"]


def test_audit_script_reports_missing_file(tmp_path):
    module = load_script("audit_data")
    code = module.main(["--data", str(tmp_path / "nope.csv"), "--out", str(tmp_path / "a.json")])
    assert code == 2


def test_audit_script_detects_sha_mismatch(tmp_path):
    data = write_frame(tmp_path / "data.csv")
    out = tmp_path / "audit.json"
    module = load_script("audit_data")
    code = module.main(["--data", str(data), "--out", str(out), "--expect-sha256", "0" * 64])
    assert code == 1


def test_verify_environment_script(tmp_path):
    out = tmp_path / "env.json"
    module = load_script("verify_environment")
    code = module.main(["--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["constants"]["n_items"] == 90
    assert report["modules"]["numpy"]["ok"] is True
    assert report["hard_failures"] == []


def test_smoke_script_produces_json_and_csv(tmp_path):
    data = write_frame(tmp_path / "data.csv", n_rows=400, seed=2)
    out = tmp_path / "smoke.json"
    csv_out = tmp_path / "smoke.csv"
    module = load_script("smoke_baselines")
    code = module.main(
        [
            "--data",
            str(data),
            "--out",
            str(out),
            "--csv",
            str(csv_out),
            "--seed",
            "3",
            "--max-subjects",
            "12",
            "--max-episodes",
            "12",
            "--max-asks",
            "3000",
            "--wall-seconds",
            "300",
            "--budget",
            "10",
            "--max-iter",
            "20",
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["test_partition_used"] is False
    assert report["results"]
    assert len(report["manifest"]["data_sha256"]) == 64
    assert report["manifest"]["data_bytes"] > 0
    assert report["manifest"]["python_version"]
    assert "git_commit" in report["manifest"]
    assert report["manifest"]["order_fingerprint_detail"]["algorithm"]
    assert len(report["manifest"]["order_fingerprint_detail"]["fit_index_sha256"]) == 64
    assert report["manifest"]["p22_source_sha256"]
    assert report["manifest"]["p3_source_sha256"]
    assert csv_out.is_file()
    header = csv_out.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("policy,role,n_episodes,n_subjects,partial_episodes")


def test_smoke_script_imports_in_a_clean_process(tmp_path):
    """独立进程没有 pytest 的 sys.path，脚本事先自己铺好 p22/p21 路径。"""
    script = Path(__file__).resolve().parents[1] / "scripts" / "smoke_baselines.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_smoke_script_rejects_missing_data(tmp_path):
    module = load_script("smoke_baselines")
    code = module.main(["--data", str(tmp_path / "nope.csv"), "--out", str(tmp_path / "s.json")])
    assert code == 2


def test_q_diagnostics_script_reports_probes(tmp_path):
    data = write_frame(tmp_path / "data.csv", n_rows=300, seed=2)
    out = tmp_path / "q.json"
    module = load_script("q_diagnostics")
    code = module.main(
        ["--data", str(data), "--out", str(out), "--seed", "3", "--max-subjects", "8"]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["result"]["scope"] == "random_mask"
    assert report["result"]["overall"]["n"] > 0
    assert report["result"]["by_n"]
    assert report["split"]["outer_test"] == "not_used"
    assert len(report["manifest"]["data_sha256"]) == 64
    assert "probes" not in report["result"]


def test_smoke_script_rejects_sha_mismatch(tmp_path):
    data = write_frame(tmp_path / "data.csv", n_rows=120, seed=4)
    out = tmp_path / "smoke.json"
    module = load_script("smoke_baselines")
    code = module.main(
        [
            "--data",
            str(data),
            "--out",
            str(out),
            "--max-subjects",
            "4",
            "--max-episodes",
            "4",
            "--max-iter",
            "10",
            "--expect-sha256",
            "0" * 64,
        ]
    )
    assert code == 1
    assert not out.exists()


def _evidence_payload():
    rows = [
        {"subject": "a1", "group": "g1", "label": 1, "pred_a": 1, "asks_a": 5, "pred_b": 1, "asks_b": 4},
        {"subject": "a2", "group": "g1", "label": 1, "pred_a": 1, "asks_a": 3, "pred_b": 1, "asks_b": 2},
        {"subject": "a3", "group": "g2", "label": 0, "pred_a": 0, "asks_a": 6, "pred_b": 1, "asks_b": 5},
    ]
    return {"method_a": "eig", "method_b": "fixed_auc", "rows": rows}


def test_paired_script_reports_intervals_without_rows(tmp_path):
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps(_evidence_payload()), encoding="utf-8")
    out = tmp_path / "paired.json"
    module = load_script("paired_analysis")
    code = module.main(
        [
            "--evidence",
            str(evidence),
            "--out",
            str(out),
            "--draws",
            "50",
            "--expect-a",
            "2,0,1,0,14",
            "--expect-b",
            "2,0,0,1,11",
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["result"]["post_hoc"] is True
    assert report["evidence"]["frozen_aggregate_checked"] is True
    assert report["result"]["units"] == "group"
    assert "rows" not in report["evidence"]
    assert report["result"]["point"]["eig"]["tp"] == 2


def test_paired_script_stops_when_frozen_aggregate_differs(tmp_path):
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps(_evidence_payload()), encoding="utf-8")
    out = tmp_path / "paired.json"
    module = load_script("paired_analysis")
    code = module.main(
        [
            "--evidence",
            str(evidence),
            "--out",
            str(out),
            "--draws",
            "10",
            "--expect-a",
            "2,1,1,0,14",
            "--expect-b",
            "2,0,0,1,11",
        ]
    )
    assert code == 1
    assert not out.exists()

