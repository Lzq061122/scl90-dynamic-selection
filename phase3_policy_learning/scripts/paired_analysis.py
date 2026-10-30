"""冻结的一对方法（EIG 与 fixed_auc）的配对不确定性分析入口。

输入是本地私有的逐人证据文件（不入库）。本脚本不训练模型、不重选阈值、
不生成题序，只做聚合对拍与重采样。输出只含聚合结果。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_PHASE3 / "src"))
sys.path.insert(0, str(_REPO / "src"))

from p3.audit import write_json  # noqa: E402
from p3.paired import (  # noqa: E402
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    TARGET_QUOTA_SECONDS,
    EvidenceError,
    check_against_frozen,
    group_bootstrap,
    load_evidence,
)


def _parse_expect(text: str | None, flag: str) -> tuple[int, int, int, int, int] | None:
    if text is None:
        return None
    parts = [int(piece.strip()) for piece in str(text).split(",")]
    if len(parts) != 5:
        raise SystemExit(f"{flag} expects tp,fn,tn,fp,total_asks (got {text!r})")
    return tuple(parts)  # type: ignore[return-value]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, help="本地逐人证据 JSON（含 subject/group/label/pred/asks）")
    parser.add_argument("--out", required=True, help="聚合结果输出路径（.json 可省略）")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--expect-a", default=None, help="EIG 冻结聚合 tp,fn,tn,fp,total_asks")
    parser.add_argument("--expect-b", default=None, help="fixed_auc 冻结聚合 tp,fn,tn,fp,total_asks")
    parser.add_argument("--individual-sensitivity", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=TARGET_QUOTA_SECONDS)
    args = parser.parse_args(argv)

    try:
        rows = load_evidence(args.evidence)
    except (OSError, EvidenceError) as exc:
        print(f"[paired] evidence rejected: {exc}", file=sys.stderr)
        return 2

    expected_a = _parse_expect(args.expect_a, "--expect-a")
    expected_b = _parse_expect(args.expect_b, "--expect-b")
    if expected_a is not None and expected_b is not None:
        try:
            check_against_frozen(rows, expected_a=expected_a, expected_b=expected_b)
        except EvidenceError as exc:
            print(f"[paired] frozen aggregate not reproduced: {exc}", file=sys.stderr)
            return 1

    started = time.perf_counter()
    result = group_bootstrap(
        rows,
        draws=args.draws,
        seed=args.seed,
        individual_sensitivity=args.individual_sensitivity,
    )
    elapsed = time.perf_counter() - started

    payload = {
        "config": {
            "draws": int(args.draws),
            "seed": int(args.seed),
            "individual_sensitivity": bool(args.individual_sensitivity),
            "max_seconds": float(args.max_seconds),
            "expect_a": list(expected_a) if expected_a else None,
            "expect_b": list(expected_b) if expected_b else None,
        },
        "evidence": {
            "n_rows": len(rows),
            "frozen_aggregate_checked": expected_a is not None and expected_b is not None,
        },
        "result": result,
        "resource": {
            "elapsed_seconds": round(elapsed, 4),
            "within_quota": elapsed <= float(args.max_seconds),
        },
        "limitations": [
            "条件于这一次已拟合模型与已选工作点，不含重训/阈值选择/反复看 outer 的不确定性。",
            "比较对由看过点估计后提出，属事后探索性分析，不能追溯为事前主检验。",
            "组级区间是主要分析；个体级重采样仅为敏感性，不能替代。",
            "bootstrap 复制不是新增受测者，不能改善总体召回/特异下界的证据地位。",
        ],
    }
    write_json(payload, args.out)
    print(
        f"[paired] rows={len(rows)} draws={result['draws_valid']}/{result['draws_requested']} "
        f"stratified={result['stratified']} elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
