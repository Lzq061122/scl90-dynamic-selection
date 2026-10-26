"""强化固定短表基线：贪心前向选题 + 固定题量 K。

Phase 2 的现有静态基线按 L1 系数或单题 AUC 排序，二者都是“一次性排序”，
没有显式考虑前 K 题联合起来的预测价值。这里补上按验证集平衡准确率逐步贪心
加入题目的固定短表，用于检验“动态选题不优于固定短表”是否只是静态基线太弱。

贪心只用训练集拟合、验证集打分；测试集只报告。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2.baselines import fixed_lr_curve, greedy_forward_order, l1_order  # noqa: E402
from p2.config import ANALYSIS_READY, OUTPUT_DIR, PHASE1_SRC, SPEC_FLOOR  # noqa: E402
from p2.evaluation import select_constrained, summarize  # noqa: E402

sys.path.insert(0, str(PHASE1_SRC))

from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

K_MAX = 40
K_GRID = (5, 8, 10, 15, 20, 30, 40)
THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TARGETS = (0.90, 0.95, 0.98)
DEFAULT_SEEDS = (20261021, 1, 2)


def run_seed(seed: int, df, X, y) -> list[dict]:
    names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
    tr, va, te = (np.where(names == s)[0] for s in ("train", "val", "test"))
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    orders = {}
    t0 = time.time()
    orders["greedy"], _ = greedy_forward_order(X_tr, y_tr, X_va, y_va, k_max=K_MAX)
    greedy_seconds = time.time() - t0
    orders["l1"], _, _ = l1_order(X_tr, y_tr, X_va, y_va)

    rows: list[dict] = []
    for name, order in orders.items():
        val_rows = fixed_lr_curve(X_tr, y_tr, X_va, y_va, order, K_GRID, thrs=THRS)
        for target in TARGETS:
            best = select_constrained(val_rows, target, SPEC_FLOOR)
            row = {
                "seed": seed,
                "order": name,
                "target": target,
                "feasible": best is not None,
                "params": json.dumps(best) if best else "",
                "greedy_seconds": greedy_seconds if name == "greedy" else float("nan"),
                "order_top10": " ".join(str(x) for x in order[:10]),
            }
            if best is None:
                rows.append(row)
                continue
            k = int(best["k"])
            model = fit_fixed_lr(X_tr, y_tr, order, k, 0)
            p_te = fixed_lr_proba(model, X_te, order, k)
            pred = (p_te >= best["thr"]).astype(int)
            m = summarize(y_te, pred, np.full(len(y_te), k))
            row.update(
                k=k,
                cost_mean=float(k),
                recall=m["sensitivity"],
                specificity=m["specificity"],
                balanced_accuracy=m["balanced_accuracy"],
            )
            rows.append(row)
    return rows


_DATA: tuple | None = None


def _init_worker() -> None:
    global _DATA
    df, X, labels = load_dataset(ANALYSIS_READY)
    _DATA = (df, X, labels["y"])


def _work(seed: int) -> list[dict]:
    df, X, y = _DATA  # type: ignore[misc]
    return run_seed(seed, df, X, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for seed, part in zip(seeds, pool.map(_work, seeds)):
            rows.extend(part)
            print(f"[seed {seed}] {len(part)} rows ({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(Path(OUTPUT_DIR) / "greedy_baseline.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
