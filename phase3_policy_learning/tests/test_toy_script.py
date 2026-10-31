"""CLI entry for the synthetic value check."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    path = _SCRIPTS / name
    spec = importlib.util.spec_from_file_location(f"_toy_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_script_writes_report_and_q_tables(tmp_path: Path) -> None:
    module = load_script("toy_value.py")
    out_dir = tmp_path / "run"
    code = module.main(["--out-dir", str(out_dir), "--seeds", "0", "--episodes", "200"])
    assert code == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    tables = json.loads((out_dir / "q_tables.json").read_text(encoding="utf-8"))
    assert len(report["result"]["cells"]) == 2
    assert {cell["task"] for cell in report["result"]["cells"]} == {"xor", "control"}
    assert len(report["manifest"]["source_sha256"]) == 64
    assert report["result"]["asks_total"] <= report["config"]["caps"]["asks"]
    assert len(tables["tables"]) == 2
    assert tables["tables"][0]["rows"]


def test_script_refuses_to_overwrite(tmp_path: Path) -> None:
    module = load_script("toy_value.py")
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    with pytest.raises(SystemExit):
        module.main(["--out-dir", str(out_dir), "--seeds", "0", "--episodes", "50"])


def test_script_refuses_to_expand_the_episode_cap(tmp_path: Path) -> None:
    module = load_script("toy_value.py")
    with pytest.raises(SystemExit):
        module.main(
            [
                "--out-dir",
                str(tmp_path / "run"),
                "--seeds",
                "0,1,2",
                "--episodes",
                "20000",
            ]
        )


def test_script_runs_in_a_clean_process() -> None:
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run(
        [sys.executable, str(_SCRIPTS / "toy_value.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "--out-dir" in out.stdout
