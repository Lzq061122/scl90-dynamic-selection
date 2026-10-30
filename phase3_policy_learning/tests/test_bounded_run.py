"""进程级超时包装的验收测试。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_bounded.py"


def _run(tmp_path, timeout, args):
    out = tmp_path / "bound.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--timeout", str(timeout), "--out", str(out), "--"] + args,
        capture_output=True,
        text=True,
        timeout=60,
    )
    payload = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return proc, payload


def test_timeout_kills_the_child_and_is_reported(tmp_path):
    started = time.time()
    proc, payload = _run(
        tmp_path, "0.8", [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    elapsed = time.time() - started
    assert elapsed < 25.0
    assert payload["timed_out"] is True
    assert payload["exit_code"] != 0
    assert payload["elapsed_seconds"] < 25.0
    assert proc.returncode != 0


def test_fast_command_is_not_marked_as_timeout(tmp_path):
    proc, payload = _run(
        tmp_path, "30", [sys.executable, "-c", "print('ok')"]
    )
    assert payload["timed_out"] is False
    assert payload["exit_code"] == 0
    assert "ok" in payload["stdout_tail"]
    assert proc.returncode == 0
