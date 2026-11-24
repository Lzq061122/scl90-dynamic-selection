"""历史 82/72 漏报复核（C0-3）的探索脚本。

目标：不依赖报告叙述，直接从历史产物重算，并尽可能恢复当时的停止配置。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_indices  # noqa: E402


def main() -> None:
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    te = idx["test"]
    print(f"test n={len(te)} positives={int(ds.y[te].sum())}")

    hist = pd.read_csv(C.HIST_ERROR_FILE)
    print("hist rows", len(hist), "ids match", set(hist.record_id) == set(ds.frame.record_id.to_numpy()[te]))

    # 以 record_id 对齐到我的数组
    pos_of = {rid: i for i, rid in enumerate(ds.frame.record_id.to_numpy())}
    rows = np.array([pos_of[r] for r in hist.record_id])
    y = ds.y[rows]
    pred = hist.y_pred.to_numpy()
    cost = hist.cost.to_numpy()
    print("y match", np.array_equal(y, hist.y_true.to_numpy()))
    print("FN", int(((y == 1) & (pred == 0)).sum()), "FP", int(((y == 0) & (pred == 1)).sum()))
    print("mean cost", cost.mean(), "recall", pred[y == 1].mean())

    # 从原始答卷重算条件（不用历史列）
    c1 = (ds.total[rows] >= 70)
    c2 = (ds.pst[rows] > 43)
    c3 = (ds.max_factor_mean[rows] >= 1.0)
    k = c1.astype(int) + c2.astype(int) + c3.astype(int)
    fn = (y == 1) & (pred == 0)
    print("FN by #conditions", pd.Series(k[fn]).value_counts().sort_index().to_dict())
    print("archived cols agree:", np.allclose(hist.total.to_numpy(), ds.total[rows]),
          np.allclose(hist.pst.to_numpy(), ds.pst[rows]),
          np.allclose(hist.max_factor_mean.to_numpy(), ds.max_factor_mean[rows]))

    # 轨迹缓存
    z = np.load(C.HIST_TRAJ_CACHE, allow_pickle=True)
    PS = z["PS_te"]
    print("PS shape", PS.shape, "PS[:,0] unique", np.unique(np.round(PS[:, 0], 6))[:5])

    # 从归档概率与 cost 恢复下图：p_stop 应等于 PS[i, cost]
    p_stop = PS[np.arange(len(cost)), cost]
    print("max |p_stop - archived proba| =", np.abs(p_stop - hist.proba.to_numpy()).max())

    # 搜索能完全复现 pred 的 (hi, lo, thr, min_items)
    best = None
    for min_items in (0, 1, 2, 3):
        for hi in C.HI_GRID + (1.01, 2.0):
            for lo in C.LO_GRID + (-0.01,):
                if lo >= hi:
                    continue
                hit = (PS >= hi) | (PS <= lo)
                if min_items:
                    hit[:, :min_items] = False
                hit[:, 20:] = False
                first = np.where(hit.any(axis=1), hit.argmax(axis=1), 20)
                c_ = np.minimum(first, 20)
                for thr in C.THR_GRID + (0.5,):
                    p_ = (PS[np.arange(len(cost)), c_] >= thr).astype(int)
                    agree = int((c_ == cost).sum()) + int((p_ == pred).sum())
                    if c_.tolist() == cost.tolist() and p_.tolist() == pred.tolist():
                        best = (min_items, hi, lo, thr)
                        print("EXACT match rule:", best)
                        raise SystemExit
                    if best is None or agree > best[0]:
                        pass
    print("no exact rule found")


if __name__ == "__main__":
    main()
