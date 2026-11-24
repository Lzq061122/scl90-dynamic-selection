"""临时探针：逐步比较我的 EIG 轨迹与历史 PS_te。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_indices  # noqa: E402
from p3c.engine import generate_trajectories  # noqa: E402
from p3c.models import fit_model  # noqa: E402
from p3c.orders import AssociationTables, EigSelector  # noqa: E402


def main() -> None:
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    X_te = ds.X[idx["test"]]
    model = fit_model("hgb", ds.X[idx["train"]], ds.y[idx["train"]], C.SPLIT_SEED)
    tables = AssociationTables(ds.X[idx["train"]])
    sel = EigSelector(tables, pool=C.CANDIDATE_POOL)
    tr = generate_trajectories(model, X_te, "eig_dynamic", 20, selector=sel)
    PS, items = tr["PS"], tr["items"]
    hist = np.load(C.HIST_TRAJ_CACHE)["PS_te"]
    for k in range(21):
        match = float((np.abs(PS[:, k] - hist[:, k]) < 1e-9).mean())
        print(f"step {k:2d} match={match:.4f}  maxdiff={np.abs(PS[:, k] - hist[:, k]).max():.6f}")
    print("item usage at step 0..2:")
    for k in range(3):
        vals, counts = np.unique(items[:, k], return_counts=True)
        top = np.argsort(-counts)[:5]
        print(f"  k={k}:", [(int(vals[t]) + 1, int(counts[t])) for t in top])


if __name__ == "__main__":
    main()
