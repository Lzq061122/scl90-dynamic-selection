"""P0 审计：Phase 2 的离线停止实现与 Phase 2.1 统一语义的偏差规模。

三件事：

1. 清点可用概率轨迹缓存（主划分 20 步、10 种子 20 步、3 种子 × 3 口径 40 步）。
2. 对每个缓存、每个 (hi, lo, thr, max_items) 网格点，比较 Phase 2 的
   ``apply_stop`` 与 Phase 2.1 ``apply_stop`` 的预测差异。
3. 统计"0 题早停"的实际发生情况（min_items=0 且首列概率越过 lo/hi）。

不做任何参数选择，只量化偏差；选参重放由 audit_selection_replay.py 负责。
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
    SEEDS,
    THR_GRID,
    ensure_dirs,
)
from p21.stop_semantics import REASON_EARLY_NEGATIVE, REASON_EARLY_POSITIVE, StopRule, apply_stop, apply_stop_legacy  # noqa: E402

from p2.labels import compute_label_versions  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402


def collect_cases(df, labels) -> list[dict]:
    """返回 [{name, seed, version, budget_cap, PS_va, PS_te, y_va, y_te}]。"""
    cases: list[dict] = []
    y0 = labels["R0"]

    cache = PHASE2_OUTPUT / f"traj_cache_{SEEDS[0]}.npz"
    if cache.exists():
        z = np.load(cache)
        names = stratified_group_split(y0, df["pattern_hash"].to_numpy(), seed=SEEDS[0])
        va = np.where(names == "val")[0]
        te = np.where(names == "test")[0]
        cases.append(
            {
                "name": "main_20step",
                "seed": SEEDS[0],
                "version": "R0",
                "budget_cap": 20,
                "PS_va": z["PS_va"],
                "PS_te": z["PS_te"],
                "y_va": y0[va],
                "y_te": y0[te],
            }
        )

    for seed in SEEDS:
        path = PHASE2_OUTPUT / f"rob_cache_{seed}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        names = stratified_group_split(y0, df["pattern_hash"].to_numpy(), seed=seed)
        va = np.where(names == "val")[0]
        te = np.where(names == "test")[0]
        cases.append(
            {
                "name": f"rob_{seed}_20step",
                "seed": seed,
                "version": "R0",
                "budget_cap": 20,
                "PS_va": z["PS_va"],
                "PS_te": z["PS_te"],
                "y_va": y0[va],
                "y_te": y0[te],
            }
        )

    for seed in (SEEDS[0], 1, 2):
        for version in ("R0", "R_inclusive", "R_strict"):
            path = PHASE2_OUTPUT / f"ext_cache_{seed}_{version}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            y = labels[version]
            names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
            va = np.where(names == "val")[0]
            te = np.where(names == "test")[0]
            cases.append(
                {
                    "name": f"ext_{seed}_{version}_40step",
                    "seed": seed,
                    "version": version,
                    "budget_cap": 40,
                    "PS_va": z["PS_va"],
                    "PS_te": z["PS_te"],
                    "y_va": y[va],
                    "y_te": y[te],
                }
            )
    return cases


def audit_case(case: dict) -> tuple[dict, list[dict]]:
    name = case["name"]
    budget_cap = case["budget_cap"]
    rows: list[dict] = []
    stats = {
        "name": name,
        "seed": case["seed"],
        "version": case["version"],
        "budget_cap": budget_cap,
        "n_val": int(len(case["y_va"])),
        "n_test": int(len(case["y_te"])),
        "configs": 0,
        "splits_with_pred_diff": 0,
        "max_pred_diff_samples": 0,
        "max_cost_diff_samples": 0,
        "zero_item_stops_legacy": 0,
        "zero_item_stops_v2": 0,
        "p0_below_lo_max": 0.0,
        "p0_quantiles": {},
    }
    budgets = [b for b in BUDGET_GRID if b <= budget_cap]
    n_cfg = 0
    for split in ("va", "te"):
        PS = case[f"PS_{split}"]
        p0 = PS[:, 0]
        stats["p0_quantiles"][split] = {
            q: float(np.quantile(p0, q)) for q in (0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0)
        }
        for budget in budgets:
            for hi in HI_GRID:
                for lo in LO_GRID:
                    if lo >= hi:
                        continue
                    for thr in THR_GRID:
                        n_cfg += 1
                        rule = StopRule("S3", budget, hi=hi, lo=lo, thr=thr)
                        cost_v, pred_v, reason = apply_stop(PS, rule)
                        cost_l, pred_l = apply_stop_legacy(
                            PS, hi=hi, lo=lo, thr=thr, max_items=budget
                        )
                        d_pred = int((pred_v != pred_l).sum())
                        d_cost = int((cost_v != cost_l).sum())
                        if d_pred == 0 and d_cost == 0:
                            continue
                        stats["splits_with_pred_diff"] += 1
                        stats["max_pred_diff_samples"] = max(stats["max_pred_diff_samples"], d_pred)
                        stats["max_cost_diff_samples"] = max(stats["max_cost_diff_samples"], d_cost)
                        zero_l = int((cost_l == 0).sum())
                        zero_v = int((cost_v == 0).sum())
                        stats["zero_item_stops_legacy"] += zero_l
                        stats["zero_item_stops_v2"] += zero_v
                        rows.append(
                            {
                                "case": name,
                                "split": split,
                                "budget": budget,
                                "hi": hi,
                                "lo": lo,
                                "thr": thr,
                                "n": int(len(pred_v)),
                                "diff_pred": d_pred,
                                "diff_cost": d_cost,
                                "legacy_pos": int(pred_l.sum()),
                                "v2_pos": int(pred_v.sum()),
                                "zero_cost_legacy": zero_l,
                                "zero_cost_v2": zero_v,
                            }
                        )
    stats["configs"] = n_cfg
    return stats, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    ensure_dirs()
    t0 = time.time()

    df, X, labels = load_dataset()
    labels = compute_label_versions(X)
    cases = collect_cases(df, labels)
    print(f"[cases] {len(cases)}: " + ", ".join(c["name"] for c in cases), flush=True)

    all_stats = []
    all_rows = []
    for case in cases:
        stats, rows = audit_case(case)
        all_stats.append(stats)
        all_rows.extend(rows)
        print(
            f"[{case['name']}] cfg={stats['configs']} diff_splits={stats['splits_with_pred_diff']} "
            f"max_diff={stats['max_pred_diff_samples']} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    pd.DataFrame(all_stats).to_csv(
        OUTPUT_DIR / "p0_cache_audit.csv", index=False, encoding="utf-8-sig"
    )
    if all_rows:
        pd.DataFrame(all_rows).to_csv(
            OUTPUT_DIR / "p0_config_diff.csv", index=False, encoding="utf-8-sig"
        )
    (OUTPUT_DIR / "p0_audit_summary.json").write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] {time.time() - t0:.0f}s -> {OUTPUT_DIR / 'p0_cache_audit.csv'}")


if __name__ == "__main__":
    main()
