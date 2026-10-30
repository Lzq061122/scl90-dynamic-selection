"""只读数据审计入口。

用法：
    python phase3_policy_learning/scripts/audit_data.py --data <analysis_ready.csv> --out <report.json>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_PHASE3 / "src"))
sys.path.insert(0, str(_REPO / "src"))

from p3.audit import audit_file, write_json  # noqa: E402
from p3.constants import SPLIT_SEED  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SCL-90 Phase3 read-only data audit")
    parser.add_argument("--data", required=True, help="path to analysis_ready.csv")
    parser.add_argument("--out", required=True, help="path to the JSON report")
    parser.add_argument("--expect-sha256", default=None, help="expected file digest")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)

    try:
        report = audit_file(args.data, expect_sha256=args.expect_sha256, seed=args.seed)
    except FileNotFoundError as exc:
        print(f"[audit] {exc}", file=sys.stderr)
        return 2

    write_json(report, args.out)
    failures = report.get("hard_failures", [])
    print(f"[audit] rows={report['n_rows']} items={report['n_items']} out={args.out}")
    if failures:
        for item in failures:
            print(f"[audit][FAIL] {item}", file=sys.stderr)
        return 1
    print("[audit] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
