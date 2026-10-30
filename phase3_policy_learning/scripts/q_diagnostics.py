"""q(k|s,j) 的多类诊断入口：只在 fit/inner 分区上运行，不训练预测器。

用法::

    python phase3_policy_learning/scripts/q_diagnostics.py \
        --data <analysis_ready.csv> --seed 20261030 \
        --max-subjects 256 --out <q.json> [--expect-sha256 <digest>]

口径：探针按已答题数分层，目标题与已答子集只由 (seed, 行号, n) 决定；
q 与 fit 无条件边际在同一受测者、同一目标上配对比较。输出仅聚合指标，
不包含逐人答卷、行号或标签。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_PHASE3 / "src"))
sys.path.insert(0, str(_REPO / "src"))

from p3.assoc import TrainAnswers  # noqa: E402
from p3.audit import _python, sha256_file, write_json  # noqa: E402
from p3.constants import ITEM_COLS, SPLIT_SEED  # noqa: E402
from p3.q_diagnostics import (  # noqa: E402
    Q_N_VALUES,
    SCOPE_RANDOM_MASK,
    probe_states,
    score_probes,
)
from p3.scoring import r0_labels  # noqa: E402
from p3.split import build_splits  # noqa: E402

MANIFEST_KEYS = ("data_sha256", "data_bytes", "data_rows")


def _index_sha256(index) -> str:
    text = ",".join(str(int(value)) for value in index)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SCL-90 Phase3 q(k|s,j) diagnostics")
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--max-subjects", type=int, default=256)
    parser.add_argument("--max-probes", type=int, default=1536)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expect-sha256", default=None)
    args = parser.parse_args(argv)

    target = Path(args.data)
    if not target.is_file():
        print(f"[qdiag] data file not found: {target}", file=sys.stderr)
        return 2

    digest = sha256_file(target)
    if args.expect_sha256 is not None and digest != args.expect_sha256.strip().lower():
        print("[qdiag][FAIL] sha256 mismatch", file=sys.stderr)
        return 1

    import pandas as pd

    frame = pd.read_csv(target, encoding="utf-8-sig")
    missing = [column for column in ITEM_COLS if column not in frame.columns]
    if missing:
        print(f"[qdiag][FAIL] missing item columns: {','.join(missing)}", file=sys.stderr)
        return 1
    X = frame[list(ITEM_COLS)].to_numpy(dtype=np.int64, copy=False)
    if X.min() < 0 or X.max() > 4:
        print("[qdiag][FAIL] item values outside 0-4", file=sys.stderr)
        return 1

    y = r0_labels(X)
    splits = build_splits(X, y, seed=args.seed)
    fit_X = X[splits.fit]
    inner_X = X[splits.inner_val]
    limit = min(int(args.max_subjects), len(inner_X))
    inner_X = inner_X[:limit]

    tables = TrainAnswers(fit_X)
    probes = probe_states(inner_X, seed=args.seed, n_values=Q_N_VALUES, max_subjects=limit)
    if len(probes) > int(args.max_probes):
        probes = tuple(probes[: int(args.max_probes)])
    report = score_probes(probes, tables, inner_X, scope=SCOPE_RANDOM_MASK)
    report = {
        "config": {
            "seed": int(args.seed),
            "n_values": list(Q_N_VALUES),
            "scope": SCOPE_RANDOM_MASK,
            "max_subjects": int(args.max_subjects),
        },
        "split": {
            "fit": int(len(splits.fit)),
            "inner_val": int(len(splits.inner_val)),
            "inner_val_used": int(limit),
            "outer_val": "not_used",
            "outer_test": "not_used",
        },
        "result": {key: value for key, value in report.items() if key != "probes"},
        "manifest": {
            "data_path": str(target),
            "data_bytes": target.stat().st_size,
            "data_sha256": digest,
            "data_rows": int(X.shape[0]),
            "fit_rows": int(len(splits.fit)),
            "fit_index_sha256": _index_sha256(splits.fit),
            "inner_index_sha256": _index_sha256(splits.inner_val[:limit]),
            "inner_index_min": int(splits.inner_val[:limit].min()),
            "inner_index_max": int(splits.inner_val[:limit].max()),
            "probe_count": int(len(probes)),
            "max_probes": int(args.max_probes),
        },
    }

    write_json(_python(report), Path(args.out))
    overall = report["result"]["overall"]
    print(
        f"[qdiag] probes={overall['n']} log_loss={overall['log_loss']} "
        f"brier={overall['brier']} delta_log_loss={overall['paired_log_loss_delta']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
