"""临时探针：复核 Phase 2.1 报告 §8.1 的停止时机分布。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C
from p3c.data import load_dataset, frozen_split, split_indices
from p3c.engine import apply_stop, StopRule


def main() -> None:
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    te = split_indices(split)["test"]
    PS = np.load(C.HIST_TRAJ_CACHE)["PS_te"]
    rule = StopRule(mode="S3", max_items=20, hi=0.60, lo=0.05, thr=0.35, min_items=0)
    out = apply_stop(PS, rule, k_total=20)
    cost, reason, pred = out["cost"], out["reason"], out["pred"]
    y = ds.y[te]
    print("stop timing by reason:")
    for lo, hi, label in [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"),
                          (5, 9, "5-9"), (10, 19, "10-19"), (20, 20, "20")]:
        m = (cost >= lo) & (cost <= hi)
        print(f"  {label:>5s}: pos={int((m & (reason == 2)).sum()):4d} "
              f"neg={int((m & (reason == 3)).sum()):4d} budget={int((m & (reason == 1)).sum()):4d}")
    print("cost mean", cost.mean(), "median", np.median(cost), "p90", np.percentile(cost, 90))
    print("share <=3 items", float((cost <= 3).mean()))
    print("FP", int(((y == 0) & (pred == 1)).sum()), "FN", int(((y == 1) & (pred == 0)).sum()))
    print("FP early-positive share", float((reason[(y == 0) & (pred == 1)] == 2).mean()))
    print("FP cost<=3 share", float((cost[(y == 0) & (pred == 1)] <= 3).mean()))
    print("FP mean cost", cost[(y == 0) & (pred == 1)].mean(), "FP mean total", ds.total[te][(y == 0) & (pred == 1)].mean())
    print("TP mean cost", cost[(y == 1) & (pred == 1)].mean())


if __name__ == "__main__":
    main()
