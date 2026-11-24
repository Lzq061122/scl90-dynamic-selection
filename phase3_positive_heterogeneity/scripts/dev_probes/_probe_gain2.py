"""临时探针：逐候选比较增益（冻结模型 + 1 题已答）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_indices  # noqa: E402
from p3c.orders import AssociationTables, EigSelector, entropy  # noqa: E402

import p2.question_selector as qs  # noqa: E402


def main() -> None:
    import joblib

    frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    fmodel = frozen["model"]
    ftab = frozen["tables"]
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    X_te = ds.X[idx["test"]]
    mytab = AssociationTables(ds.X[idx["train"]])
    sel = EigSelector(mytab, pool=C.CANDIDATE_POOL)
    p2sel = qs.ExpectedInfoGainSelector(ftab, pool=C.CANDIDATE_POOL)

    i = 0
    ans = {54: int(X_te[i, 54])}
    Z = np.full((1, 90), np.nan, dtype=float)
    asked = np.zeros((1, 90), dtype=bool)
    for j, v in ans.items():
        Z[0, j] = float(v)
        asked[0, j] = True
    p_now = float(fmodel.predict_masked(Z)[0])
    print("p_now", p_now, "ans55", ans[54])

    mypool = sel.candidate_pool(asked)[0][0]
    p2pool = p2sel.candidate_pool(ans)
    print("pools equal:", list(map(int, mypool)) == p2pool, "size", len(p2pool))
    print("my pool (1-based):", [int(x) + 1 for x in mypool])

    for j in (45, 8, 49):
        # 我的 w
        w_mine = sel._weights(np.array([j]), asked, Z)[0]
        w_p2 = ftab.answer_distribution(j, ans)
        Z5 = np.repeat(Z, 5, axis=0)
        Z5[np.arange(5), j] = np.arange(5.0)
        p5 = fmodel.predict_masked(Z5)
        h = entropy(p5)
        print(
            f"item {j + 1}: w_mine={w_mine.round(6)} w_p2={w_p2.round(6)} "
            f"gain_mine={entropy(np.array([p_now]))[0] - float(np.dot(w_mine, h)):.8f} "
            f"gain_p2={entropy(np.array([p_now]))[0] - float(np.dot(w_p2, h)):.8f}"
        )


if __name__ == "__main__":
    main()
