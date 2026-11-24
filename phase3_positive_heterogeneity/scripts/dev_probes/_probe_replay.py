"""临时探针：用新引擎复现历史 EIG 轨迹（PS_te）。"""

from __future__ import annotations

import sys
import time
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
    X_tr, y_tr = ds.X[idx["train"]], ds.y[idx["train"]]
    X_te = ds.X[idx["test"]]

    t = time.time()
    model = fit_model("hgb", X_tr, y_tr, C.SPLIT_SEED)
    print(f"fit {time.time() - t:.1f}s  prior={model.predict_masked(np.full((1, 90), np.nan))[0]:.12f}")

    hist_ps = np.load(C.HIST_TRAJ_CACHE)["PS_te"]
    print("hist prior", hist_ps[0, 0])

    t = time.time()
    tables = AssociationTables(X_tr)
    print(f"tables {time.time() - t:.1f}s  mi sum top5={np.argsort(-tables.mi.sum(axis=1))[:5] + 1}")

    sel = EigSelector(tables, pool=C.CANDIDATE_POOL)
    t = time.time()
    tr = generate_trajectories(model, X_te, "eig_dynamic", 20, selector=sel, verbose=True)
    print(f"eig 20 steps {time.time() - t:.1f}s")
    PS = tr["PS"]
    print("PS[:,0] match:", np.abs(PS[:, 0] - hist_ps[:, 0]).max())
    print("max |PS - hist| =", np.abs(PS - hist_ps).max())
    print("share of steps matching within 1e-6:", float((np.abs(PS - hist_ps) < 1e-6).mean()))
    print("first item distribution:", np.bincount(tr["items"][:, 0], minlength=90).argmax() + 1)


if __name__ == "__main__":
    main()
