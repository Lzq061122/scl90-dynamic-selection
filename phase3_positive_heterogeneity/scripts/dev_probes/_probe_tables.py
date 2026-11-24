"""临时探针：比较冻结统计表与新算统计表。"""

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
from p3c.orders import AssociationTables  # noqa: E402


def main() -> None:
    import joblib

    frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    ft = frozen["tables"]
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)

    for name, rows in (
        ("train", idx["train"]),
        ("all", np.arange(len(ds))),
        ("train+val", np.concatenate([idx["train"], idx["val"]])),
    ):
        t = AssociationTables(ds.X[rows])
        print(
            f"{name:10s} marginal maxdiff={np.abs(t.marginal - ft.marginal).max():.6f} "
            f"mi maxdiff={np.abs(t.mi - ft.mi).max():.6f}"
        )
    print("frozen marginal[:5]:", ft.marginal[:5].round(4).tolist())
    t_train = AssociationTables(ds.X[idx["train"]])
    print("train  marginal[:5]:", t_train.marginal[:5].round(4).tolist())


if __name__ == "__main__":
    main()
