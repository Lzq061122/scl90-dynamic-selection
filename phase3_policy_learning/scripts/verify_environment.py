"""环境自检：解释器、依赖版本、旧模块可导入性、关键常量、数据文件存在性。

用法：
    python phase3_policy_learning/scripts/verify_environment.py --out <env.json> [--data <csv>]
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_PHASE3 / "src"))
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "phase2_1_stop_audit" / "src"))
sys.path.insert(0, str(_REPO / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(_REPO / "phase2_2_fair_baseline" / "src"))

from p3.constants import (  # noqa: E402
    DEFAULT_BUDGET,
    SMOKE_MAX_ASKS,
    SMOKE_MAX_EPISODES,
    SMOKE_MAX_SUBJECTS,
    SMOKE_WALL_SECONDS,
)


def _module_version(name: str):
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - 报告式自检需要宽捕获
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "version": getattr(module, "__version__", None)}


def build_report(data_path: str | None = None) -> dict:
    report: dict = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": platform.platform(),
        "modules": {},
        "constants": {},
        "data": {},
        "hard_failures": [],
    }

    for name in ("numpy", "pandas", "sklearn", "scipy", "pytest"):
        info = _module_version(name)
        report["modules"][name] = info
        if not info["ok"]:
            report["hard_failures"].append(f"cannot import {name}")

    for name in ("scl90ml.config", "scl90ml.data", "scl90ml.splits", "p21.stop_semantics", "p2.simulator"):
        info = _module_version(name)
        report["modules"][name] = info
        if not info["ok"]:
            report["hard_failures"].append(f"cannot import {name}")

    try:
        from scl90ml.config import BALANCED_ORDER, FIXED_ORDER, N_ITEMS

        report["constants"] = {
            "n_items": N_ITEMS,
            "fixed_order_len": len(FIXED_ORDER),
            "balanced_order_len": len(BALANCED_ORDER),
            "default_budget": DEFAULT_BUDGET,
            "smoke_limits": {
                "subjects": SMOKE_MAX_SUBJECTS,
                "episodes": SMOKE_MAX_EPISODES,
                "asks": SMOKE_MAX_ASKS,
                "wall_seconds": SMOKE_WALL_SECONDS,
            },
        }
        if N_ITEMS != 90:
            report["hard_failures"].append(f"unexpected N_ITEMS={N_ITEMS}")
    except Exception as exc:  # noqa: BLE001
        report["hard_failures"].append(f"constants unavailable: {type(exc).__name__}: {exc}")

    if data_path:
        target = Path(data_path)
        entry = {"path": str(target), "exists": target.is_file()}
        if target.is_file():
            entry["bytes"] = int(target.stat().st_size)
        else:
            report["hard_failures"].append(f"data file not found: {target}")
        report["data"] = entry

    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SCL-90 Phase3 environment self-check")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", default=None)
    args = parser.parse_args(argv)

    report = build_report(args.data)
    target = Path(args.out)
    if target.suffix == "":
        target = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[env] python={report['python']['version']} out={target}")
    if report["hard_failures"]:
        for item in report["hard_failures"]:
            print(f"[env][FAIL] {item}", file=sys.stderr)
        return 1
    print("[env] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
