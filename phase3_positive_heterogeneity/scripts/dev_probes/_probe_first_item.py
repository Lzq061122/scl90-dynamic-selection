"""临时探针：从历史轨迹反推历史第一步问了哪道题。"""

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


def main() -> None:
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    X_te = ds.X[idx["test"]]
    X_tr, y_tr = ds.X[idx["train"]], ds.y[idx["train"]]
    model = fit_model("hgb", X_tr, y_tr, C.SPLIT_SEED)
    hist = np.load(C.HIST_TRAJ_CACHE)["PS_te"]

    # 用历史冻结模型对照
    import joblib

    frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    fmodel = frozen["model"]

    n_probe = 3
    for i in range(n_probe):
        Z = np.full((90, 90), np.nan)
        Z[np.arange(90), np.arange(90)] = X_te[i].astype(float)
        p_after = model.predict_masked(Z)
        hits = np.where(np.abs(p_after - hist[i, 1]) < 1e-9)[0] + 1
        Z2 = np.full((90, 90), np.nan)
        Z2[np.arange(90), np.arange(90)] = X_te[i].astype(float)
        p_after_f = fmodel.predict_masked(Z2)
        hits_f = np.where(np.abs(p_after_f - hist[i, 1]) < 1e-9)[0] + 1
        print(f"sample {i}: hist p1={hist[i, 1]:.12f}  candidate items (mine)={hits[:6]}  (frozen)={hits_f[:6]}")
        print("   ans[:6]", X_te[i, :6], " my p0", model.predict_masked(np.full((1, 90), np.nan))[0])

    tables = AssociationTables(X_tr)
    sel = EigSelector(tables, pool=C.CANDIDATE_POOL)
    import p2.question_selector as qs

    p2sel = qs.ExpectedInfoGainSelector(frozen["tables"], pool=C.CANDIDATE_POOL)
    Z = np.full((1, 90), np.nan)
    print("my pick:", sel.select(model, Z, np.zeros((1, 90), bool), np.array([hist[0, 0]]))[0] + 1)
    best, scored = p2sel.score(fmodel, {}, hist[0, 0])
    print("p2 pick:", best + 1, "top5", [(j + 1, round(g, 8)) for j, g in scored[:5]])
    print("my top gains need internal access; compare picks only")


if __name__ == "__main__":
    main()
