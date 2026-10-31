"""Checks for the prepare-only protocol CLI; no torch, no training."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "real_protocol.py"


def load_script():
    spec = importlib.util.spec_from_file_location("real_protocol_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "evidence").mkdir(parents=True)
    (run / "report.json").write_text(
        json.dumps({"skipped_policies": ["eig", "dynamic_greedy"]}), encoding="utf-8"
    )
    (run / "results.csv").write_text("policy,mean_asks\nfixed_auc,8.7\n", encoding="utf-8")
    return run


def test_writes_protocol_and_inventory(tmp_path: Path) -> None:
    module = load_script()
    run = make_run(tmp_path)
    out = tmp_path / "protocol"
    assert module.main(["--run-dir", str(run), "--out", str(out)]) == 0
    payload = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["protocol"]["training_authorized"] is False
    assert payload["executed"]["training"] is False
    assert payload["executed"]["gradient_updates"] == 0
    assert len(payload["protocol"]["candidates"]) == 2
    names = {item["name"] for item in payload["assets"]["items"]}
    assert "report.json" in names and "evidence/model.pkl" in names
    assert payload["manifest"]["source_sha256"]["real_protocol.py"]


def test_refuses_to_overwrite_and_missing_directory(tmp_path: Path) -> None:
    module = load_script()
    run = make_run(tmp_path)
    out = tmp_path / "protocol.json"
    out.write_text("{}", encoding="utf-8")
    assert module.main(["--run-dir", str(run), "--out", str(out)]) == 2
    assert module.main(["--run-dir", str(tmp_path / "nope"), "--out", str(tmp_path / "x.json")]) == 2


def test_help_runs_in_a_clean_process() -> None:
    out = subprocess.run(
        [sys.executable, str(_SCRIPT), "--help"], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0
    assert "--run-dir" in out.stdout
