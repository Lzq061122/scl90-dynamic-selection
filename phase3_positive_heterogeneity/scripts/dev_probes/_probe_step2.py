"""临时探针：比较第 2 步（1 题已答）双方的选择。"""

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
from p3c.models import fit_model  # noqa: E402
from p3c.orders import AssociationTables, EigSelector  # noqa: E402

import p2.question_selector as qs  # noqa: E402


def main() -> None:
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    X_te = ds.X[idx["test"]]
    model = fit_model("hgb", ds.X[idx["train"]], ds.y[idx["train"]], C.SPLIT_SEED)
    tables = AssociationTables(ds.X[idx["train"]])
    sel = EigSelector(tables, pool=C.CANDIDATE_POOL)
    import joblib

    frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    p2sel = qs.ExpectedInfoGainSelector(frozen["tables"], pool=C.CANDIDATE_POOL)

    for i in range(4):
        ans = {54: int(X_te[i, 54])}
        Z = np.full((1, 90), np.nan)
        asked = np.zeros((1, 90), dtype=bool)
        for j, v in ans.items():
            Z[0, j] = v
            asked[0, j] = True
        p_now = float(model.predict_masked(Z)[0])
        mine = int(sel.select(model, Z, asked, np.array([p_now]))[0]) + 1
        best, scored = p2sel.score(model, ans, p_now)
        print(
            f"row {i}: ans55={ans[54]} p={p_now:.4f} mine={mine} p2={best + 1} "
            f"top3 p2={[(j + 1, round(g, 6)) for j, g in scored[:3]]}"
        )


if __name__ == "__main__":
    main()
