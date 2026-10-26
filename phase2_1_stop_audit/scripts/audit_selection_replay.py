"""P0 选参重放：按 Phase 2 的协议重跑选参，比较修正语义前后的结论。

Phase 2 的 ``sweep_stop`` 对每个 (hi, lo, thr, max_items) 先用 ``apply_stop`` 求题量，
再用 ``PS[cost] >= thr`` 统一重判标签。这会让「提前判阳」在 ``thr > hi`` 时被记成阴性，
让「提前判阴」在 ``thr < lo`` 时被记成阳性，也会让 0 题早停的样本被整体翻转。

本脚本对 10 个随机种子各做两次完整选参：

* ``legacy``：完全复刻 Phase 2 的题量与标签口径。
* ``v2``：题量不变（题量只由 hi/lo/min_items/max_items 决定），标签改用触发分支的语义。

两条路径各自在验证集上选参、在测试集上评估，输出可行率与指标差异。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from p21.config import (  # noqa: E402
    BUDGET_GRID,
    HI_GRID,
    LO_GRID,
    OUTPUT_DIR,
    PHASE2_OUTPUT,
    RECALL_TARGETS,
    SEEDS,
    SPEC_FLOOR,
    THR_GRID,
    ensure_dirs,
)
from p21.stop_semantics import (  # noqa: E402
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    StopRule,
    apply_stop,
)

from p2.labels import compute_label_versions  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.metrics import binary_metrics  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

GRIDS = {
    "evaluate_default": (0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
    "declared_THRS": THR_GRID,
}


def _rows_for(PS, y, thrs, semantic):
    """单个 (概率轨迹, 标签) 的完整网格。返回 list[dict]。"""
    rows = []
    n = len(y)
    idx = np.arange(n)
    for max_items in BUDGET_GRID:
        if max_items > PS.shape[1] - 1:
            continue
        for hi in HI_GRID:
            for lo in LO_GRID:
                if lo >= hi:
                    continue
                rule = StopRule("S3", max_items, hi=hi, lo=lo, thr=0.5)
                cost, _, reason = apply_stop(PS, rule)
                at_cost = PS[idx, cost]
                for thr in thrs:
                    if semantic == "legacy":
                        pred = (at_cost >= thr).astype(int)
                    else:
                        pred = np.where(
                            reason == REASON_EARLY_POSITIVE,
                            1,
                            np.where(
                                reason == REASON_EARLY_NEGATIVE,
                                0,
                                (at_cost >= thr).astype(int),
                            ),
                        )
                    m = binary_metrics(y, pred)
                    rows.append(
                        {
                            "hi": hi,
                            "lo": lo,
                            "thr": thr,
                            "max_items": max_items,
                            "cost_mean": float(cost.mean()),
                            "recall": m["sensitivity"],
                            "specificity": m["specificity"],
                            "balanced_accuracy": m["balanced_accuracy"],
                        }
                    )
    return rows


def _select(rows, target):
    feasible = [
        r
        for r in rows
        if r["recall"] >= target - 1e-9 and r["specificity"] >= SPEC_FLOOR - 1e-9
    ]
    if not feasible:
        return None
    feasible.sort(key=lambda r: (r["cost_mean"], -r["recall"], -r["specificity"]))
    return feasible[0]


def _eval(PS, y, cfg, semantic):
    rule = StopRule("S3", int(cfg["max_items"]), hi=cfg["hi"], lo=cfg["lo"], thr=cfg["thr"])
    cost, pred, _ = apply_stop(PS, rule)
    if semantic == "legacy":
        pred = (PS[np.arange(len(y)), cost] >= cfg["thr"]).astype(int)
    m = binary_metrics(y, pred)
    return {
        "cost_mean": float(cost.mean()),
        "recall": m["sensitivity"],
        "specificity": m["specificity"],
        "balanced_accuracy": m["balanced_accuracy"],
    }


def main() -> None:
    ensure_dirs()
    df, X, labels = load_dataset()
    labels = compute_label_versions(X)
    y0 = labels["R0"]

    out_rows = []
    for seed in SEEDS:
        path = PHASE2_OUTPUT / f"rob_cache_{seed}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        names = stratified_group_split(y0, df["pattern_hash"].to_numpy(), seed=seed)
        va = np.where(names == "val")[0]
        te = np.where(names == "test")[0]
        PS_va, PS_te = z["PS_va"], z["PS_te"]
        y_va, y_te = y0[va], y0[te]

        for grid_name, thrs in GRIDS.items():
            legacy_rows = _rows_for(PS_va, y_va, thrs, "legacy")
            v2_rows = _rows_for(PS_va, y_va, thrs, "v2")
            for target in RECALL_TARGETS:
                best_l = _select(legacy_rows, target)
                best_v = _select(v2_rows, target)
                rec = {
                    "seed": seed,
                    "grid": grid_name,
                    "target": target,
                    "feasible_legacy": best_l is not None,
                    "feasible_v2": best_v is not None,
                }
                if best_l:
                    rec["legacy_cfg"] = json.dumps(
                        {k: best_l[k] for k in ("hi", "lo", "thr", "max_items")}
                    )
                    rec["legacy_val"] = json.dumps(
                        {k: best_l[k] for k in ("cost_mean", "recall", "specificity")}
                    )
                    for sem in ("legacy", "v2"):
                        e = _eval(PS_te, y_te, best_l, sem)
                        for k, v in e.items():
                            rec[f"legacy_sel_test_{sem}_{k}"] = v
                if best_v:
                    rec["v2_cfg"] = json.dumps(
                        {k: best_v[k] for k in ("hi", "lo", "thr", "max_items")}
                    )
                    rec["v2_val"] = json.dumps(
                        {k: best_v[k] for k in ("cost_mean", "recall", "specificity")}
                    )
                    for sem in ("legacy", "v2"):
                        e = _eval(PS_te, y_te, best_v, sem)
                        for k, v in e.items():
                            rec[f"v2_sel_test_{sem}_{k}"] = v
                out_rows.append(rec)
        print(f"[seed {seed}] done", flush=True)

    out = pd.DataFrame(out_rows)
    out.to_csv(OUTPUT_DIR / "p0_selection_replay.csv", index=False, encoding="utf-8-sig")

    summary = []
    for (grid_name, target), g in out.groupby(["grid", "target"]):
        summary.append(
            {
                "grid": grid_name,
                "target": target,
                "n_seeds": len(g),
                "feasible_rate_legacy": float(g["feasible_legacy"].mean()),
                "feasible_rate_v2": float(g["feasible_v2"].mean()),
                "legacy_sel_test_recall_legacy": g.get(
                    "legacy_sel_test_legacy_recall", pd.Series(dtype=float)
                ).mean(),
                "legacy_sel_test_recall_v2": g.get(
                    "legacy_sel_test_v2_recall", pd.Series(dtype=float)
                ).mean(),
                "legacy_sel_test_cost": g.get(
                    "legacy_sel_test_v2_cost_mean", pd.Series(dtype=float)
                ).mean(),
                "v2_sel_test_recall_v2": g.get(
                    "v2_sel_test_v2_recall", pd.Series(dtype=float)
                ).mean(),
                "v2_sel_test_cost": g.get(
                    "v2_sel_test_v2_cost_mean", pd.Series(dtype=float)
                ).mean(),
            }
        )
    pd.DataFrame(summary).to_csv(
        OUTPUT_DIR / "p0_selection_replay_summary.csv", index=False, encoding="utf-8-sig"
    )
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"[done] -> {OUTPUT_DIR / 'p0_selection_replay.csv'}")


if __name__ == "__main__":
    main()
