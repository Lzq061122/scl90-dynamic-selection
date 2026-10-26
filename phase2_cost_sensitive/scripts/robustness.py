"""多随机种子稳健性：主结论（动态停止 vs 固定短表）是否依赖某一次划分。

每个种子重新划分（分组、70/15/15）、重新训练模型与关联表、重新在验证集
选参数，测试集只报告。种子之间不做任何共享。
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
sys.path.insert(0, str(ROOT.parent / "src"))

from p2.baselines import l1_order, single_item_order
from p2.config import ANALYSIS_READY, OUTPUT_DIR, PHASE1_SRC, SPEC_FLOOR, ensure_dirs
from p2.evaluation import (
    apply_stop,
    dynamic_trajectory,
    fixed_trajectory,
    select_constrained,
    summarize,
    sweep_fixed_k,
    sweep_stop,
)
from p2.partial_response_model import PartialResponseModel
from p2.question_selector import AssociationTables, ExpectedInfoGainSelector
from p2.simulator import StoppingRule
from scl90ml.data import load_dataset
from scl90ml.splits import stratified_group_split

sys.path.insert(0, str(PHASE1_SRC))

from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba  # noqa: E402
from scl90ml.metrics import binary_metrics  # noqa: E402

SEEDS = [20261021, 1, 2, 3, 4, 5, 6, 7, 8, 9]
MAX_STEPS = 20
K_GRID = (5, 8, 10, 15, 20)
THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TARGETS = (0.90, 0.95)


def run_seed(seed: int, df, X, y) -> list[dict]:
    names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
    tr = np.where(names == "train")[0]
    va = np.where(names == "val")[0]
    te = np.where(names == "test")[0]
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    cache = Path(OUTPUT_DIR) / f"rob_cache_{seed}.npz"
    if cache.exists():
        z = np.load(cache)
        PS_va, PS_te = z["PS_va"], z["PS_te"]
        FS_va, FS_te = z["FS_va"], z["FS_te"]
        order_auc = single_item_order(X_tr, y_tr)
    else:
        model = PartialResponseModel(seed=seed)
        model.fit(X_tr, y_tr)
        tables = AssociationTables(X_tr)
        order_l1, _, _ = l1_order(X_tr, y_tr, X_va, y_va)
        order_auc = single_item_order(X_tr, y_tr)
        selector = ExpectedInfoGainSelector(tables)
        PS_va, _ = dynamic_trajectory(model, selector, X_va, MAX_STEPS)
        PS_te, _ = dynamic_trajectory(model, selector, X_te, MAX_STEPS)
        FS_va = fixed_trajectory(model, order_l1, X_va, MAX_STEPS)
        FS_te = fixed_trajectory(model, order_l1, X_te, MAX_STEPS)
        np.savez_compressed(
            cache, PS_va=PS_va, PS_te=PS_te, FS_va=FS_va, FS_te=FS_te
        )

    rows = {
        "dyn_stop": sweep_stop(PS_va, y_va, MAX_STEPS),
        "fix_k": sweep_fixed_k(FS_va, y_va, K_GRID),
    }
    lr_models = {k: fit_fixed_lr(X_tr, y_tr, order_auc, k, 0) for k in K_GRID}
    lr_rows = []
    for k in K_GRID:
        p_va = fixed_lr_proba(lr_models[k], X_va, order_auc, k)
        for thr in THRS:
            m = binary_metrics(y_va, (p_va >= thr).astype(int))
            lr_rows.append(
                {
                    "k": k,
                    "thr": float(thr),
                    "cost_mean": float(k),
                    "recall": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                }
            )
    rows["lr_k"] = lr_rows

    out = []
    for target in TARGETS:
        best = select_constrained(rows["dyn_stop"], target, SPEC_FLOOR)
        if best:
            rule = StoppingRule(
                "dynamic", int(best["max_items"]), hi=best["hi"], lo=best["lo"], thr=best["thr"]
            )
            cost, pred = apply_stop(PS_te, rule, thr=best["thr"])
            out.append(
                {
                    "seed": seed,
                    "target": target,
                    "method": "D_dynamic_stop",
                    "params": json.dumps(best),
                    **summarize(y_te, pred, cost),
                }
            )

        best = select_constrained(rows["fix_k"], target, SPEC_FLOOR)
        if best:
            k = int(best["k"])
            pred = (FS_te[:, k] >= best["thr"]).astype(int)
            out.append(
                {
                    "seed": seed,
                    "target": target,
                    "method": "A_fixed_k_l1",
                    "params": json.dumps(best),
                    **summarize(y_te, pred, np.full(len(y_te), k)),
                }
            )

        best = select_constrained(rows["lr_k"], target, SPEC_FLOOR)
        if best:
            k = int(best["k"])
            pred = (fixed_lr_proba(lr_models[k], X_te, order_auc, k) >= best["thr"]).astype(int)
            out.append(
                {
                    "seed": seed,
                    "target": target,
                    "method": "B1_fixed_lr",
                    "params": json.dumps(best),
                    **summarize(y_te, pred, np.full(len(y_te), k)),
                }
            )
    return out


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
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    ensure_dirs()
    out_dir = Path(OUTPUT_DIR)
    df, X, labels = load_dataset(ANALYSIS_READY)
    y = labels["y"]

    rows: list[dict] = []
    t_all = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker
    ) as pool:
        for seed, part in zip(SEEDS, pool.map(_work, SEEDS)):
            rows.extend(part)
            print(f"[seed {seed}] {len(part)} rows (elapsed {time.time() - t_all:.0f}s)", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "robustness_seeds.csv", index=False, encoding="utf-8-sig")

    summary = []
    for target in TARGETS:
        sub = table[table["target"] == target]
        for method in ("D_dynamic_stop", "A_fixed_k_l1", "B1_fixed_lr"):
            m = sub[sub["method"] == method]
            row = {
                "target": target,
                "method": method,
                "n_seeds": int(len(m)),
                "feasible_rate": float(len(m) / len(SEEDS)),
            }
            for col in ("cost_mean", "sensitivity", "specificity", "balanced_accuracy"):
                row[f"{col}_mean"] = float(m[col].mean()) if len(m) else float("nan")
                row[f"{col}_sd"] = float(m[col].std(ddof=1)) if len(m) > 1 else float("nan")
                row[f"{col}_min"] = float(m[col].min()) if len(m) else float("nan")
                row[f"{col}_max"] = float(m[col].max()) if len(m) else float("nan")
            summary.append(row)

    pd.DataFrame(summary).to_csv(
        out_dir / "robustness_summary.csv", index=False, encoding="utf-8-sig"
    )

    pairs = []
    for target in TARGETS:
        d = table[(table["target"] == target) & (table["method"] == "D_dynamic_stop")]
        a = table[(table["target"] == target) & (table["method"] == "A_fixed_k_l1")]
        b = table[(table["target"] == target) & (table["method"] == "B1_fixed_lr")]
        dd = d.set_index("seed")
        for name, other in (("A_fixed_k_l1", a), ("B1_fixed_lr", b)):
            oo = other.set_index("seed")
            common = dd.index.intersection(oo.index)
            if len(common) < 2:
                continue
            for col in ("cost_mean", "sensitivity", "specificity", "balanced_accuracy"):
                diff = (dd.loc[common, col] - oo.loc[common, col]).to_numpy()
                pairs.append(
                    {
                        "target": target,
                        "comparison": f"D_minus_{name}",
                        "metric": col,
                        "n": int(len(diff)),
                        "mean_diff": float(diff.mean()),
                        "sd_diff": float(diff.std(ddof=1)),
                        "ci95_low": float(diff.mean() - 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
                        "ci95_high": float(diff.mean() + 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
                    }
                )
    pd.DataFrame(pairs).to_csv(
        out_dir / "robustness_pairs.csv", index=False, encoding="utf-8-sig"
    )
    print(f"[done] {out_dir / 'robustness_seeds.csv'}")


if __name__ == "__main__":
    main()
