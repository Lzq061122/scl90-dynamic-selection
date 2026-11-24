"""临时探针：历史停止原因与 FN 画像。"""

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
    hist = pd.read_csv(C.HIST_ERROR_FILE)
    pos_of = {r: i for i, r in enumerate(ds.frame.record_id.to_numpy())}
    rows = np.array([pos_of[r] for r in hist.record_id])
    PS = np.load(C.HIST_TRAJ_CACHE)["PS_te"]
    rule = StopRule(mode="S3", max_items=20, hi=0.60, lo=0.05, thr=0.35, min_items=0)
    out = apply_stop(PS, rule, k_total=20)
    y = ds.y[rows]
    print("cost match", np.array_equal(out["cost"].astype(int), hist.cost.to_numpy()))
    print("pred match", np.array_equal(out["pred"].astype(int), hist.y_pred.to_numpy()))
    fn = (y == 1) & (out["pred"] == 0)
    print("FN", int(fn.sum()), "reasons", pd.Series(out["reason"][fn]).value_counts().to_dict())
    print("mean total FN", ds.total[rows][fn].mean(), "mean maxfac", ds.max_factor_mean[rows][fn].mean())
    print("FN item mean", out["cost"][fn].mean(), "median", np.median(out["cost"][fn]))
    mf = ds.max_factor_mean[rows][fn]
    print("maxfac >=1 & <1.1:", int(((mf >= 1.0) & (mf < 1.1)).sum()), "of", int(fn.sum()))
    print("test positives by group", pd.Series(ds.group[rows][y == 1]).value_counts().sort_index().to_dict())
    print("FN by group", pd.Series(ds.group[rows][fn]).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
