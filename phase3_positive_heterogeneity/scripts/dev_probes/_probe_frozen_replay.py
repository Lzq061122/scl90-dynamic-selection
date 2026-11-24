"""临时探针：用冻结模型 + 新引擎复现历史轨迹（应为逐位一致）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_indices  # noqa: E402
from p3c.engine import generate_trajectories, apply_stop, StopRule  # noqa: E402
from p3c.orders import AssociationTables, EigSelector  # noqa: E402


class Adapter:
    def __init__(self, inner):
        self.inner = inner

    def predict_masked(self, Z):
        return self.inner.predict_masked(np.asarray(Z, dtype=float))


def main() -> None:
    import joblib

    frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    model = Adapter(frozen["model"])
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    X_te = ds.X[idx["test"]]
    tables = AssociationTables(ds.X[idx["train"]])
    sel = EigSelector(tables, pool=C.CANDIDATE_POOL)

    t = time.time()
    tr = generate_trajectories(model, X_te, "eig_dynamic", 20, selector=sel)
    print(f"replay {time.time() - t:.1f}s")
    PS = tr["PS"]
    hist = np.load(C.HIST_TRAJ_CACHE)["PS_te"]
    match = (np.abs(PS - hist) < 1e-12).mean()
    print("share of PS entries matching exactly:", float(match), "maxdiff:", float(np.abs(PS - hist).max()))

    rule = StopRule(mode="S3", max_items=20, hi=0.60, lo=0.05, thr=0.35, min_items=0)
    out = apply_stop(PS, rule, k_total=20)
    y = ds.y[idx["test"]]
    print("FN:", int(((y == 1) & (out["pred"] == 0)).sum()), "cost mean:", float(out["cost"].mean()))
    import pandas as pd

    histdf = pd.read_csv(C.HIST_ERROR_FILE)
    print("cost equal to archive:", bool(np.array_equal(out["cost"].astype(int), histdf.cost.to_numpy())))
    print("pred equal to archive:", bool(np.array_equal(out["pred"].astype(int), histdf.y_pred.to_numpy())))


if __name__ == "__main__":
    main()
