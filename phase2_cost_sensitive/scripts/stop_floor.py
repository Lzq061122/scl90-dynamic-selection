"""停止规则加“最小题量下限”：能否在不牺牲题量的前提下修掉早停误报。

研究报告 §9 指出，动态停止的 220 个假阳性平均只问了 2.89 题，早停误报是特异度
损失的主要来源。这里在停止规则上加一个 min_items 参数，在验证集上重新选参数，
看它把误报压下去多少、代价是多少题。

复用 `outputs/ext_cache_<seed>_R0.npz` 的轨迹，不重新训练。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2.config import ANALYSIS_READY, OUTPUT_DIR, PHASE1_SRC, SPEC_FLOOR  # noqa: E402
from p2.evaluation import apply_stop, select_constrained, summarize, sweep_stop  # noqa: E402
from p2.stopping_policy import StoppingRule  # noqa: E402

sys.path.insert(0, str(PHASE1_SRC))

from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

SEEDS = (20261021, 1, 2)
TARGETS = (0.90, 0.95)
THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
BUDGETS = (6, 8, 10, 15, 20, 30)
MIN_ITEMS_GRID = (0, 2, 3, 4, 5)


def main() -> None:
    df, X, labels = load_dataset(ANALYSIS_READY)
    y = labels["y"]
    rows: list[dict] = []

    for seed in SEEDS:
        cache = Path(OUTPUT_DIR) / f"ext_cache_{seed}_R0.npz"
        if not cache.exists():
            print(f"[skip] {cache.name} 不存在")
            continue
        z = np.load(cache)
        names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
        va = np.where(names == "val")[0]
        te = np.where(names == "test")[0]
        PS_va, PS_te = z["PS_va"], z["PS_te"]
        y_va, y_te = y[va], y[te]

        sweep = sweep_stop(
            PS_va, y_va, item_cap=PS_va.shape[1] - 1, thrs=THRS,
            budgets=BUDGETS, min_items_grid=MIN_ITEMS_GRID,
        )
        for target in TARGETS:
            for floor in MIN_ITEMS_GRID:
                sub = [r for r in sweep if r["min_items"] == floor]
                best = select_constrained(sub, target, SPEC_FLOOR)
                row = {
                    "seed": seed,
                    "target": target,
                    "min_items": floor,
                    "feasible": best is not None,
                    "params": json.dumps(best) if best else "",
                }
                if best is not None:
                    rule = StoppingRule(
                        "dynamic", int(best["max_items"]), hi=best["hi"], lo=best["lo"],
                        thr=best["thr"], min_items=floor,
                    )
                    cost, pred = apply_stop(PS_te, rule, thr=best["thr"])
                    m = summarize(y_te, pred, cost)
                    row.update(
                        cost_mean=m["cost_mean"],
                        recall=m["sensitivity"],
                        specificity=m["specificity"],
                        balanced_accuracy=m["balanced_accuracy"],
                    )
                rows.append(row)
        print(f"[seed {seed}] done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(Path(OUTPUT_DIR) / "stop_floor.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
