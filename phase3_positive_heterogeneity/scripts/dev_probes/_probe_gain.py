"""临时探针：逐步比较 EIG 增益计算。"""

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
from p3c.orders import AssociationTables, entropy  # noqa: E402


def main() -> None:
    import joblib

    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    model = fit_model("hgb", ds.X[idx["train"]], ds.y[idx["train"]], C.SPLIT_SEED)
    frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    fmodel = frozen["model"]
    tables = frozen["tables"]

    pool = sorted(
        range(90), key=lambda j: -tables.mi.sum(axis=1)[j]
    )[:C.CANDIDATE_POOL]
    print("pool (1-based):", [p + 1 for p in pool])
    p0 = float(model.predict_masked(np.full((1, 90), np.nan))[0])
    h0 = float(entropy(np.array([p0]))[0])
    print("p0", p0, "h0", h0)

    rows = np.nan * np.ones((len(pool) * 5, 90))
    k = 0
    for j in pool:
        for v in range(5):
            rows[k, j] = float(v)
            k += 1
    p_after = fmodel.predict_masked(rows).reshape(len(pool), 5)
    h_after = entropy(p_after)
    gains = []
    for i, j in enumerate(pool):
        w = tables.marginal[j]
        gains.append((j + 1, h0 - float(np.dot(w, h_after[i]))))
    gains.sort(key=lambda x: -x[1])
    print("frozen-model gains top8:", [(j, round(g, 8)) for j, g in gains[:8]])

    import p2.question_selector as qs

    sel = qs.ExpectedInfoGainSelector(tables, pool=C.CANDIDATE_POOL)
    best, scored = sel.score(fmodel, {}, p0)
    print("p2 selector top8:", [(j + 1, round(g, 8)) for j, g in scored[:8]])
    print("my marginal-based w for item 55:", tables.marginal[54].round(4))


if __name__ == "__main__":
    main()
