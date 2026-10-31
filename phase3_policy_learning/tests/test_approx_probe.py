"""The probe script refuses real input, refuses overwrite, and reports the checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "approx_probe.py"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_real_questionnaire_input_is_refused(tmp_path) -> None:
    done = run("--out-dir", str(tmp_path / "probe"), "--real-input")
    assert done.returncode == 2
    assert "not authorized" in done.stderr


def test_existing_output_directory_is_refused(tmp_path) -> None:
    target = tmp_path / "occupied"
    target.mkdir()
    done = run("--out-dir", str(target))
    assert done.returncode == 2
    assert "refusing to overwrite" in done.stderr


def test_probe_writes_the_report_and_stays_inside_the_budget(tmp_path) -> None:
    target = tmp_path / "probe"
    done = run(
        "--out-dir",
        str(target),
        "--episodes",
        "120",
        "--asks",
        "400",
        "--wall-seconds",
        "120",
    )
    assert done.returncode == 0, done.stderr
    report = json.loads((target / "report.json").read_text(encoding="utf-8"))

    assert set(report["checks"]) == {
        "zero_vs_unanswered_encoding",
        "illegal_action_blocked",
        "checkpoint_roundtrip",
        "target_has_no_grad",
    }
    assert all(report["checks"].values())
    assert len(report["cells"]) == 6
    budget = report["manifest"]["budget"]
    assert budget["episodes_used"] <= 120
    assert budget["asks_used"] <= 400
    assert report["manifest"]["real_input_authorized"] is False
    assert report["manifest"]["config"]["state_dim"] == 180
    assert len(report["manifest"]["source_sha256"]["approx.py"]) == 64
    for cell in report["cells"]:
        assert (target / cell["checkpoint"]).exists()
        assert cell["parameters_finite"] is True
