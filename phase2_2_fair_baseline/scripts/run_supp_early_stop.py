"""补充对照：给固定题序配上与 D 相同的 S3 早停规则。

主协议（EXPERIMENT_SPEC.md）里 F_* 用 S0（预算 K、无早停），D 用 S3，
这个不对称是为了复现“固定短表 vs 动态停止”的原始对比。本脚本把同一条
S3 规则加到三种固定轨迹上，补齐停止语义对称的那一格。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P22_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P22_ROOT / "src"))

from p22.config import (
    BUDGET_GRID,
    CACHE_DIR,
    DATA_PATH,
    HI_GRID,
    LO_GRID,
    OUTPUT_DIR,
    SEEDS,
    SPEC_FLOOR,
    TARGETS,
    THR_GRID,
)
from p22.protocol import outer_split

from p21.policy_eval import select_constrained, sweep_policy
from p21.stop_semantics import apply_stop, rule_from_dict
from scl90ml.data import compute_r0_labels, load_dataset, pattern_hash


FIELDS = [
    "seed",
    "target",
    "order_name",
    "status",
    "cost_mean",
    "cost_median",
    "cost_p90",
    "recall",
    "specificity",
    "balanced_accuracy",
    "meets_recall",
    "meets_spec",
    "max_items",
    "hi",
    "lo",
    "thr",
]


def _eval(FS: np.ndarray, y: np.ndarray, cfg: dict) -> dict:
    cost, pred, _ = apply_stop(FS, rule_from_dict(cfg))
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "cost_mean": float(cost.mean()),
        "cost_median": float(np.median(cost)),
        "cost_p90": float(np.percentile(cost, 90)),
        "recall": rec,
        "specificity": spec,
        "balanced_accuracy": (rec + spec) / 2,
        "meets_recall": int(rec >= cfg["_target"]),
        "meets_spec": int(spec >= SPEC_FLOOR),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUTPUT_DIR / "supp_fixed_early_stop.csv"))
    args = ap.parse_args()

    _, X, _ = load_dataset(DATA_PATH)
    y = compute_r0_labels(X)["y"]
    groups = pattern_hash(X)

    rows = []
    for seed in SEEDS:
        sp = outer_split(X, y, groups, seed)
        cache = np.load(CACHE_DIR / f"seed_{seed}.npz")
        if not np.array_equal(cache["va_index"], sp.va):
            raise RuntimeError(f"seed {seed} 的缓存划分与当前划分不一致")
        for name in ("auc", "l1", "greedy"):
            FS_va = cache[f"FS_{name}_va"].astype(float)
            FS_te = cache[f"FS_{name}_te"].astype(float)
            val_rows = sweep_policy(
                FS_va, sp.y_va, "S3", BUDGET_GRID, HI_GRID, LO_GRID, THR_GRID
            )
            for target in TARGETS:
                best = select_constrained(val_rows, target, SPEC_FLOOR)
                base = {"seed": seed, "target": target, "order_name": name}
                if best is None:
                    base["status"] = "val_infeasible"
                    rows.append(base)
                    continue
                cfg = dict(best)
                cfg["_target"] = target
                res = _eval(FS_te, sp.y_te, cfg)
                base.update({"status": "ok", **res})
                base.update(
                    {
                        "max_items": int(best["max_items"]),
                        "hi": float(best["hi"]),
                        "lo": float(best["lo"]),
                        "thr": float(best["thr"]),
                    }
                )
                rows.append(base)

    df = pd.DataFrame(rows, columns=FIELDS)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    ok = df[df["status"] == "ok"]
    print(
        ok.groupby(["target", "order_name"])
        .agg(
            n=("seed", "size"),
            cost=("cost_mean", "mean"),
            recall=("recall", "mean"),
            spec=("specificity", "mean"),
            meets=("meets_recall", "sum"),
        )
        .round(3)
        .to_string()
    )
    print(f"wrote {args.out} rows={len(df)}")


if __name__ == "__main__":
    main()
