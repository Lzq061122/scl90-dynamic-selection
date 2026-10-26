"""P1/P2：四种停止策略在 90/95/98% 召回目标下的完整对照。

对每个随机种子、每条概率轨迹（动态选题 PS / 固定题序 FS）：

1. 在验证集上按 (max_items, hi, lo, thr) 网格枚举，每个网格点记录题量与指标。
2. 按 Phase 2 同一套约束（召回 >= 目标、特异度 >= 0.80、平均题量最小）选参。
3. 在测试集上评估选中配置，并按 P2 要求归入四种情形。

用法：
    python scripts/run_p1_p2.py --cases rob      # 10 种子 × 20 步
    python scripts/run_p1_p2.py --cases ext      # 3 种子 × 3 标签口径 × 40 步
    python scripts/run_p1_p2.py --cases all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    STOP_MODES,
    THR_GRID,
    ensure_dirs,
)
from p21.policy_eval import (  # noqa: E402
    classify_target,
    evaluate_policy,
    select_constrained,
    sweep_policy,
)

from p2.labels import compute_label_versions  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402


def _load_cases(kind: str, df, labels) -> list[dict]:
    cases: list[dict] = []
    y0 = labels["R0"]
    if kind in ("rob", "all"):
        for seed in SEEDS:
            path = PHASE2_OUTPUT / f"rob_cache_{seed}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            names = stratified_group_split(y0, df["pattern_hash"].to_numpy(), seed=seed)
            va, te = np.where(names == "val")[0], np.where(names == "test")[0]
            cases.append(
                {
                    "case": f"rob_{seed}",
                    "seed": seed,
                    "version": "R0",
                    "PS_va": z["PS_va"],
                    "PS_te": z["PS_te"],
                    "FS_va": z["FS_va"],
                    "FS_te": z["FS_te"],
                    "y_va": y0[va],
                    "y_te": y0[te],
                }
            )
    if kind in ("ext", "all"):
        for seed in (SEEDS[0], 1, 2):
            for version in ("R0", "R_inclusive", "R_strict"):
                path = PHASE2_OUTPUT / f"ext_cache_{seed}_{version}.npz"
                if not path.exists():
                    continue
                z = np.load(path)
                y = labels[version]
                names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
                va, te = np.where(names == "val")[0], np.where(names == "test")[0]
                cases.append(
                    {
                        "case": f"ext_{seed}_{version}",
                        "seed": seed,
                        "version": version,
                        "PS_va": z["PS_va"],
                        "PS_te": z["PS_te"],
                        "FS_va": z["FS_va"],
                        "FS_te": z["FS_te"],
                        "y_va": y[va],
                        "y_te": y[te],
                    }
                )
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="rob", choices=["rob", "ext", "all"])
    args = ap.parse_args()
    ensure_dirs()
    t0 = time.time()

    df, X, labels = load_dataset()
    labels = compute_label_versions(X)
    cases = _load_cases(args.cases, df, labels)
    print(f"[cases] {len(cases)}", flush=True)

    summary_rows = []
    for case in cases:
        budgets = [b for b in BUDGET_GRID if b <= case["PS_va"].shape[1] - 1]
        for traj, key in (("dynamic", "PS"), ("fixed", "FS")):
            t = time.time()
            rows = {}
            for mode in STOP_MODES:
                rows[mode] = sweep_policy(
                    case[f"{key}_va"],
                    case["y_va"],
                    mode,
                    budgets,
                    HI_GRID,
                    LO_GRID,
                    THR_GRID,
                )
            print(
                f"[{case['case']}/{traj}] sweep {[(m, len(r)) for m, r in rows.items()]} "
                f"{time.time() - t:.1f}s",
                flush=True,
            )
            for target in RECALL_TARGETS:
                for mode in STOP_MODES:
                    best = select_constrained(rows[mode], target, SPEC_FLOOR)
                    rec = {
                        "case": case["case"],
                        "seed": case["seed"],
                        "version": case["version"],
                        "traj": traj,
                        "mode": mode,
                        "target": target,
                        "n_val": len(case["y_va"]),
                        "n_test": len(case["y_te"]),
                        "feasible_val": best is not None,
                    }
                    if best is None:
                        rec["classify"] = "val_infeasible"
                        summary_rows.append(rec)
                        continue
                    cfg = {
                        "mode": mode,
                        "max_items": int(best["max_items"]),
                        "hi": float(best["hi"]),
                        "lo": float(best["lo"]),
                        "thr": float(best["thr"]),
                    }
                    rec["cfg"] = json.dumps(cfg)
                    for k in (
                        "cost_mean",
                        "recall",
                        "specificity",
                        "balanced_accuracy",
                        "early_pos_rate",
                        "early_neg_rate",
                        "zero_item_rate",
                    ):
                        rec[f"val_{k}"] = best[k]
                    te = evaluate_policy(case[f"{key}_te"], case["y_te"], cfg)
                    for k, v in te.items():
                        rec[f"test_{k}"] = v
                    rec["classify"] = classify_target(best, te, target, SPEC_FLOOR)
                    summary_rows.append(rec)
        print(f"[case {case['case']}] done {time.time() - t0:.0f}s", flush=True)

    out = pd.DataFrame(summary_rows)
    tag = args.cases
    out.to_csv(OUTPUT_DIR / f"p1_policy_summary_{tag}.csv", index=False, encoding="utf-8-sig")

    print()
    print("=== 可行率（验证集 / 测试集达标）===")
    piv = out.pivot_table(
        index=["target", "traj", "mode"],
        values="feasible_val",
        aggfunc="mean",
    )
    print(piv.to_string())
    print()
    print("=== 测试集达标率 ===")
    out["meets_test"] = out["classify"] == "test_meets"
    piv2 = out.pivot_table(index=["target", "traj", "mode"], values="meets_test", aggfunc="mean")
    print(piv2.to_string())
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
