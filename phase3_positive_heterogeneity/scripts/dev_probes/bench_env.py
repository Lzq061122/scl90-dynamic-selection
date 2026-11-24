"""一次性的环境与吞吐基准（不是研究结果，只用于排期）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_indices  # noqa: E402
from p3c.models import fit_model  # noqa: E402


def main() -> None:
    t0 = time.time()
    ds = load_dataset()
    print(f"load {time.time() - t0:.1f}s  n={len(ds)}")
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    idx = split_indices(split)
    X_tr, y_tr = ds.X[idx["train"]], ds.y[idx["train"]]
    X_te = ds.X[idx["test"]]

    for name in C.MODEL_NAMES:
        t = time.time()
        model = fit_model(name, X_tr, y_tr, C.PRIMARY_SEED)
        fit_s = time.time() - t
        Z = np.full((len(X_te), 90), np.nan, dtype=float)
        for k in (1, 5, 10):
            Z[:, :k] = X_te[:, :k]
        t = time.time()
        model.predict_masked(Z)
        p_small = time.time() - t
        big = np.repeat(Z, 125, axis=0)
        t = time.time()
        model.predict_masked(big)
        p_big = time.time() - t
        print(
            f"{name:6s} fit {fit_s:6.1f}s | predict n=2155 {p_small * 1000:6.1f}ms "
            f"| predict n={len(big)} {p_big:6.2f}s"
        )


if __name__ == "__main__":
    main()
