"""遮蔽轨迹：动态选题与固定题序共用同一个部分作答模型。"""

from __future__ import annotations

import numpy as np

from p2.evaluation import dynamic_trajectory, fixed_trajectory
from p2.partial_response_model import PartialResponseModel
from p2.question_selector import AssociationTables, ExpectedInfoGainSelector

from .config import MAX_STEPS


def fit_engine(sp, seed: int):
    """动态引擎只在 outer train 上拟合，与旧协议一致。"""
    model = PartialResponseModel(seed=seed).fit(sp.X_tr, sp.y_tr)
    selector = ExpectedInfoGainSelector(AssociationTables(sp.X_tr))
    return model, selector


def build_seed_trajectories(
    sp,
    orders: dict[str, list[int]],
    seed: int,
    max_steps: int = MAX_STEPS,
) -> dict:
    model, selector = fit_engine(sp, seed)
    out = {
        "PS_va": dynamic_trajectory(model, selector, sp.X_va, max_steps)[0],
        "PS_te": dynamic_trajectory(model, selector, sp.X_te, max_steps)[0],
    }
    for name, order in orders.items():
        out[f"FS_{name}_va"] = fixed_trajectory(model, order, sp.X_va, max_steps)
        out[f"FS_{name}_te"] = fixed_trajectory(model, order, sp.X_te, max_steps)
    return out


def save_npz(path, sp, orders: dict[str, list[int]], traj: dict) -> None:
    payload = {
        "y_va": sp.y_va,
        "y_te": sp.y_te,
        "va_index": sp.va,
        "te_index": sp.te,
        **{f"order_{k}": np.asarray(v, dtype=np.int64) for k, v in orders.items()},
        **{k: np.asarray(v, dtype=np.float32) for k, v in traj.items()},
    }
    np.savez_compressed(path, **payload)


def load_npz(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
