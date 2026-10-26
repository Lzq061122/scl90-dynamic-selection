"""P4：公平化固定短表——在内层交叉验证上选 K 与阈值。

Phase 2 的启发式基线 G 在同一份验证集上既选题序又选阈值（两次使用 val），
而动态方法的停止参数只来自 val。这里改成：val 内 5 折按 ``pattern_hash`` 分组，
每折用其余折训练逻辑回归、在留出折上预测，汇总成折外（OOF）预测后选 K 与阈值，
最后用整份 val 重训、在 test 上评估。

题序 ``order_auc`` 与 Phase 2 完全一致，改动只发生在选参协议。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from p21.config import (  # noqa: E402
    OUTPUT_DIR,
    PHASE2_OUTPUT,
    RECALL_TARGETS,
    SEEDS,
    SPEC_FLOOR,
    THR_GRID,
    ensure_dirs,
)

from p2.labels import compute_label_versions  # noqa: E402
from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.metrics import binary_metrics  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

K_GRID = (5, 8, 10, 15, 20, 30, 40)
N_FOLDS = 5


def _folds(groups: np.ndarray, seed: int, k: int) -> list[np.ndarray]:
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    assign = {g: i % k for i, g in enumerate(uniq)}
    fold_id = np.array([assign[g] for g in groups])
    return [np.where(fold_id == f)[0] for f in range(k)]


def main() -> None:
    ensure_dirs()
    df, X, labels = load_dataset()
    labels = compute_label_versions(X)
    y0 = labels["R0"]
    groups = df["pattern_hash"].to_numpy()
    # 与 Phase 2 的 B1_fixed_lr 使用同一题序，只改选参协议
    order = [int(x) for x in np.load(PHASE2_OUTPUT / "ext_cache_20261021_R0.npz")["order_auc"]]

    rows = []
    for seed in SEEDS:
        names = stratified_group_split(y0, groups, seed=seed)
        va, te = np.where(names == "val")[0], np.where(names == "test")[0]
        X_va, y_va = X[va], y0[va]
        X_te, y_te = X[te], y0[te]
        folds = _folds(groups[va], seed + 104729, N_FOLDS)

        oof = {}
        for k in K_GRID:
            oof[k] = np.zeros(len(va))
            for f in range(N_FOLDS):
                hold = folds[f]
                rest = np.concatenate([folds[g] for g in range(N_FOLDS) if g != f])
                model = fit_fixed_lr(X_va[rest], y_va[rest], order, k, 0)
                oof[k][hold] = fixed_lr_proba(model, X_va[hold], order, k)

        grid = []
        for k in K_GRID:
            for thr in THR_GRID:
                m = binary_metrics(y_va, (oof[k] >= thr).astype(int))
                grid.append(
                    {
                        "k": k,
                        "thr": thr,
                        "cost_mean": float(k),
                        "recall": m["sensitivity"],
                        "specificity": m["specificity"],
                        "balanced_accuracy": m["balanced_accuracy"],
                    }
                )

        for target in RECALL_TARGETS:
            feasible = [
                r
                for r in grid
                if r["recall"] >= target - 1e-9 and r["specificity"] >= SPEC_FLOOR - 1e-9
            ]
            rec = {"seed": seed, "target": target, "feasible_val": bool(feasible)}
            if not feasible:
                rows.append(rec)
                continue
            feasible.sort(key=lambda r: (r["cost_mean"], -r["recall"], -r["specificity"]))
            best = feasible[0]
            rec["k"] = best["k"]
            rec["thr"] = best["thr"]
            rec["val_oof_recall"] = best["recall"]
            rec["val_oof_specificity"] = best["specificity"]
            model = fit_fixed_lr(X_va, y_va, order, best["k"], 0)
            p_te = fixed_lr_proba(model, X_te, order, best["k"])
            m = binary_metrics(y_te, (p_te >= best["thr"]).astype(int))
            rec.update(
                {
                    "test_cost_mean": float(best["k"]),
                    "test_recall": m["sensitivity"],
                    "test_specificity": m["specificity"],
                    "test_balanced_accuracy": m["balanced_accuracy"],
                    "meets_test": bool(
                        m["sensitivity"] >= target - 1e-9
                        and m["specificity"] >= SPEC_FLOOR - 1e-9
                    ),
                }
            )
            rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "p4_fair_fixed.csv", index=False, encoding="utf-8-sig")
    print(
        out.groupby("target")
        .agg(
            n=("seed", "size"),
            feas=("feasible_val", "mean"),
            cost=("test_cost_mean", "mean"),
            rec=("test_recall", "mean"),
            spec=("test_specificity", "mean"),
            meets=("meets_test", "mean"),
        )
        .round(4)
        .to_string()
    )
    print(f"[done] -> {OUTPUT_DIR / 'p4_fair_fixed.csv'}")


if __name__ == "__main__":
    main()
