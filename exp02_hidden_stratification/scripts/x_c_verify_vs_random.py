r"""t12 追加核对（第 4 轮）：抽查 e02c 新增的 `c_vs_random_pairs.csv` 的 p 值。

只从 `_traces/c_arms` 的 npz 取 p_final、从池快照取标签，用 evaluate.mcnemar_exact 重算。

    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\x_c_verify_vs_random.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402
from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

TAU = L.STOP_TAU


def main() -> int:
    ds = L.load_dataset()
    claimed = pd.read_csv(C.sub_dir("c") / "c_vs_random_pairs.csv", encoding="utf-8-sig")
    print("rows", len(claimed), "cols", claimed.columns.tolist()[:10])

    pools, ys = {}, {}
    for baseline in L.BASELINES:
        pool = L.Pool.load(C.TRACE_DIR / "c_pool" /
                           f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        pools[baseline] = pool
        ys[baseline] = ds.y[pool.rows].astype(int)

    def rec(baseline, arm, l):
        z = np.load(C.TRACE_DIR / "c_arms" / f"{baseline}__{arm}__L{l}.npz")
        y = ys[baseline]
        return (y == 1) & (z["p_final"] >= TAU), y == 1

    checks = [("fixed_high_value", "continue_original", 10),
              ("fixed_high_value", "fixed_review", 1),
              ("fixed_high_value", "fixed_review", 10),
              ("dynamic_greedy", "continue_original", 1),
              ("dynamic_greedy", "fixed_review", 10)]
    for baseline, arm, l in checks:
        a, pos = rec(baseline, arm, l)
        b, _ = rec(baseline, "random_review", l)
        mc = V.mcnemar_exact(np.ones(int(pos.sum()), int), a[pos].astype(int), b[pos].astype(int))
        sel = claimed[(claimed["baseline"] == baseline) & (claimed["L"] == l)]
        col_arm = "arm" if "arm" in claimed.columns else None
        row = None
        if col_arm:
            hit = sel[sel["arm"] == arm]
            row = None if hit.empty else hit.iloc[0]
        p_claimed = np.nan if row is None else float(row.get("p_value_recommended", np.nan))
        print(f"{baseline:17s} {arm:18s} L={l:<2d}: {int(a.sum()):3d} vs {int(b.sum()):3d}"
              f"  delta={int(a.sum()) - int(b.sum()):+d}"
              f"  b/c={mc['b']}/{mc['c']}  p_mine={mc['p_value']:.3g}"
              f"  p_claimed={p_claimed:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
