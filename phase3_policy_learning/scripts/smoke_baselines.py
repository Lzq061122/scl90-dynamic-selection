"""受限真实烟测入口。

用法：
    python phase3_policy_learning/scripts/smoke_baselines.py \
        --data <analysis_ready.csv> --seed 20261030 \
        --max-subjects 512 --max-episodes 5000 --max-asks 200000 --wall-seconds 7200 \
        --out <smoke.json> [--csv <smoke.csv>] [--expect-sha256 <digest>]
"""

from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_PHASE3 / "src"))
sys.path.insert(0, str(_REPO / "src"))
# 强题序复用 p22，p22 又依赖 p21 的常量；独立进程运行不会继承 pytest 的 sys.path。
for _extra in ("phase2_1_stop_audit", "phase2_cost_sensitive", "phase2_2_fair_baseline"):
    sys.path.insert(0, str(_REPO / _extra / "src"))

from p3.audit import write_json  # noqa: E402
from p3.constants import (  # noqa: E402
    DEFAULT_BUDGET,
    DEFAULT_WORKPOINT,
    ITEM_COLS,
    SMOKE_MAX_ASKS,
    SMOKE_MAX_EPISODES,
    SMOKE_MAX_PREDICTIONS,
    SMOKE_MAX_SUBJECTS,
    SMOKE_WALL_SECONDS,
    SPLIT_SEED,
    STRONG_ORDER_GREEDY_STEPS,
    WORKPOINTS,
)
from p3.scoring import r0_labels  # noqa: E402
from p3.smoke import run_smoke  # noqa: E402

CSV_FIELDS = [
    "policy",
    "role",
    "n_episodes",
    "n_subjects",
    "partial_episodes",
    "partial_asks",
    "mean_reward",
    "mean_asks",
    "median_asks",
    "p90_asks",
    "p95_asks",
    "total_asks",
    "zero_ask_rate",
    "hit_budget_rate",
    "tp",
    "fn",
    "tn",
    "fp",
    "recall",
    "specificity",
    "ppv",
    "npv",
    "balanced_accuracy",
    "stop_reasons",
]


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None



def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SCL-90 Phase3 constrained real smoke test")
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--max-subjects", type=int, default=SMOKE_MAX_SUBJECTS)
    parser.add_argument("--max-episodes", type=int, default=SMOKE_MAX_EPISODES)
    parser.add_argument("--max-asks", type=int, default=SMOKE_MAX_ASKS)
    parser.add_argument("--wall-seconds", type=float, default=SMOKE_WALL_SECONDS)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--lambda-fn", type=float, default=1.0)
    parser.add_argument("--lambda-fp", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=None, help="override model iterations (diagnostics only)")
    parser.add_argument(
        "--workpoint",
        default=DEFAULT_WORKPOINT,
        choices=sorted(WORKPOINTS),
        help="recall/specificity workpoint; primary=0.95/0.80, secondary=0.90/0.80, dev=0.80/0.80",
    )
    parser.add_argument("--min-recall", type=float, default=None, help="override workpoint recall")
    parser.add_argument(
        "--min-specificity", type=float, default=None, help="override workpoint specificity"
    )
    parser.add_argument(
        "--max-predictions",
        type=int,
        default=SMOKE_MAX_PREDICTIONS,
        help="cap on precomputed prefix reveals (independent of the ASK budget)",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--expect-sha256", default=None, help="expected data digest")
    parser.add_argument(
        "--greedy-steps",
        type=int,
        default=STRONG_ORDER_GREEDY_STEPS,
        help="leading greedy choices for the strong order (rest filled by fit AUC)",
    )
    parser.add_argument(
        "--evidence-dir",
        default=None,
        help="optional local directory for model, split, orders, stops and per-person rows",
    )

    args = parser.parse_args(argv)

    target = Path(args.data)
    if not target.is_file():
        print(f"[smoke] data file not found: {target}", file=sys.stderr)
        return 2

    digest = _sha256(target)
    if args.expect_sha256 is not None:
        expected = args.expect_sha256.strip().lower()
        if digest != expected:
            print(f"[smoke][FAIL] sha256 mismatch: expected {expected}, got {digest}", file=sys.stderr)
            return 1

    import pandas as pd

    frame = pd.read_csv(target, encoding="utf-8-sig")
    missing = [c for c in ITEM_COLS if c not in frame.columns]
    if missing:
        print(f"[smoke][FAIL] missing item columns: {','.join(missing)}", file=sys.stderr)
        return 1

    X = frame[list(ITEM_COLS)].to_numpy(dtype=np.int64, copy=False)
    if X.min() < 0 or X.max() > 4:
        print("[smoke][FAIL] item values outside 0-4", file=sys.stderr)
        return 1
    y = r0_labels(X)

    params = {"max_iter": args.max_iter} if args.max_iter else None
    evidence_meta = {
        "data_path": str(target),
        "data_bytes": int(target.stat().st_size),
        "data_sha256": digest,
        "data_rows": int(X.shape[0]),
        "r0_positive": int(y.sum()),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
    }
    try:
        report = run_smoke(
            X,
            y,
            seed=args.seed,
            max_subjects=args.max_subjects,
            max_episodes=args.max_episodes,
            max_asks=args.max_asks,
            wall_seconds=args.wall_seconds,
            lambda_fn=args.lambda_fn,
            lambda_fp=args.lambda_fp,
            budget=args.budget,
            model_params=params,
            workpoint=args.workpoint,
            min_recall=args.min_recall,
            min_specificity=args.min_specificity,
            max_predictions=args.max_predictions,
            greedy_steps=args.greedy_steps,
            evidence_dir=args.evidence_dir,
            evidence_meta=evidence_meta if args.evidence_dir else None,
        )
    except FileExistsError as exc:
        print(f"[smoke][FAIL] {exc}", file=sys.stderr)
        return 2

    config = report["config"]
    detail = config.get("order_fingerprint_detail") or {}
    report["manifest"] = {
        "data_path": str(target),
        "data_bytes": target.stat().st_size,
        "data_sha256": digest,
        "data_rows": int(X.shape[0]),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "sklearn_version": _package_version("scikit-learn"),
        "git_commit": _git_commit(),
        "model_params_hash": config.get("model_params_hash"),
        "order_fingerprint": config.get("order_fingerprint"),
        "order_fingerprint_detail": detail,
        "fit_rows": detail.get("fit_rows"),
        "fit_index_sha256": detail.get("fit_index_sha256"),
        "fit_content_sha256": detail.get("fit_content_sha256"),
        "p22_source_sha256": detail.get("p22_source_sha256"),
        "p3_source_sha256": detail.get("p3_source_sha256"),
        "order_lr_fits": report["limits"].get("order_lr_fits"),
        "order_lr_fits_upper_bound": report["limits"].get("order_lr_fits_upper_bound"),
        "evidence_exported": report.get("evidence") is not None,
        "order_generation_seconds": report["limits"].get("order_generation_seconds"),
        "limits": report["limits"],
        "workpoint": config.get("workpoint"),
        "seed": int(args.seed),
    }

    write_json(report, args.out)
    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for row in report["results"]:
                payload = {k: row[k] for k in CSV_FIELDS if k != "stop_reasons"}
                payload["stop_reasons"] = str(row["stop_reasons"])
                writer.writerow(payload)

    limits = report["limits"]
    print(
        f"[smoke] workpoint={report['config']['workpoint']} episodes={limits['episodes_used']} "
        f"asks={limits['asks_used']} partial={limits['partial_episodes']} "
        f"stopped_by={limits['stopped_by']} elapsed={limits['elapsed_seconds']:.1f}s out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
