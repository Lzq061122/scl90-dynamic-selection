"""临时探针：打印 EigSelector 第 0 步的候选与增益。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_indices  # noqa: E402
from p3c.models import fit_model  # noqa: E402
from p3c.orders import AssociationTables, EigSelector, entropy  # noqa: E402


def main() -> None:
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    model = fit_model("hgb", ds.X[idx["train"]], ds.y[idx["train"]], C.SPLIT_SEED)
    tables = AssociationTables(ds.X[idx["train"]])
    sel = EigSelector(tables, pool=C.CANDIDATE_POOL)

    Z = np.full((1, 90), np.nan)
    asked = np.zeros((1, 90), dtype=bool)
    p_now = np.array([float(model.predict_masked(Z)[0])])
    pool_idx, _ = sel.candidate_pool(asked)
    print("pool:", [int(x) + 1 for x in pool_idx[0]])
    h_now = entropy(p_now)
    gains = []
    for c in range(pool_idx.shape[1]):
        cand = pool_idx[:, c]
        cand_safe = np.where(cand >= 0, cand, 0)
        n = 1
        hypo = np.repeat(Z, 5, axis=0)
        r = np.repeat(np.arange(n), 5)
        cc = np.repeat(cand_safe, 5)
        vv = np.tile(np.arange(5, dtype=float), n)
        hypo[r, cc] = vv
        p_after = model.predict_masked(hypo).reshape(n, 5)
        h_after = entropy(p_after)
        w = tables.marginal[cand_safe]
        exp_h = (w * h_after).sum(axis=1)
        gains.append((int(cand_safe[0]) + 1, float(h_now[0] - exp_h[0])))
    gains.sort(key=lambda x: -x[1])
    print("my gains top8:", [(j, round(g, 8)) for j, g in gains[:8]])
    print("weights check item 55:", tables.marginal[54].round(4))

    # 直接对照：item 55 的 p_after
    for v in range(5):
        z = np.full((1, 90), np.nan)
        z[0, 54] = float(v)
        print("  p_after[55,v=%d] = %.10f" % (v, model.predict_masked(z)[0]))
    z = np.full((5, 90), np.nan)
    z[:, 54] = np.arange(5.0)
    print("  batch:", np.round(model.predict_masked(z), 10))
    hypo = np.repeat(np.full((1, 90), np.nan), 5, axis=0)
    hypo[np.repeat(np.arange(1), 5), np.repeat([54], 5)] = np.arange(5.0)
    print("  hypo :", np.round(model.predict_masked(hypo), 10))
    print("  hypo row1:", np.nanmax(hypo[1]), np.isnan(hypo[1]).sum())


if __name__ == "__main__":
    main()
