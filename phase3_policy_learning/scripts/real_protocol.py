"""Write the prepare-only real training protocol and the asset inventory.

This entry never trains: it validates the frozen envelope, inventories the
second-split assets by hash, and refuses to write over an existing directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_REPO / "src"))
for _pkg in ("phase2_1_stop_audit", "phase2_cost_sensitive", "phase2_2_fair_baseline"):
    sys.path.insert(0, str(_REPO / _pkg / "src"))

from p3.real_protocol import (  # noqa: E402
    ProtocolError,
    asset_inventory,
    protocol_payload,
    validate_protocol,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return out.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="frozen second-split output directory")
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    out = Path(args.out)
    if out.suffix != ".json":
        out = out.with_suffix(".json")
    if out.exists():
        print(f"[real-protocol] refusing to overwrite {out}")
        return 2
    if not run_dir.is_dir():
        print(f"[real-protocol] missing run directory: {run_dir}")
        return 2

    try:
        payload = validate_protocol(protocol_payload())
    except ProtocolError as exc:
        print(f"[real-protocol] invalid protocol: {exc}")
        return 1

    report = {
        "protocol": payload,
        "assets": asset_inventory(run_dir),
        "manifest": {
            "python_version": platform.python_version(),
            "git_commit": _git_commit(),
            "source_sha256": {
                "real_protocol.py": _sha256(_HERE.parents[1] / "src" / "p3" / "real_protocol.py"),
                "real_protocol_script.py": _sha256(_HERE),
                "approx.py": _sha256(_HERE.parents[1] / "src" / "p3" / "approx.py"),
            },
            "run_dir": str(run_dir),
        },
        "executed": {
            "training": False,
            "gradient_updates": 0,
            "hgb_fit": 0,
            "lr_fit": 0,
            "inner_selection": False,
            "outer_evaluation": False,
        },
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    present = sum(1 for item in report["assets"]["items"] if item["status"] == "present")
    print(
        f"[real-protocol] candidates={len(payload['candidates'])} "
        f"present_assets={present} training=disabled -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
