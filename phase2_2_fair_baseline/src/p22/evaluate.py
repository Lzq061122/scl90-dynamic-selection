"""固定短表的扫描、选参与评估。动态部分复用 p21 的停止语义。"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scl90ml.metrics import binary_metrics, item_stats

from .config import K_GRID, THR_GRID


def fixed_cols(order: list[int], k: int) -> list[int]:
    return [item - 1 for item in order[:k]]


def fit_final_fixed(sp, order: list[int], k: int, seed: int = 0) -> Pipeline:
    """最终固定短表模型：只用 outer train 拟合。"""
    cols = fixed_cols(order, k)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(max_iter=3000, solver="lbfgs", random_state=seed),
            ),
        ]
    )
    model.fit(sp.X[sp.tr][:, cols], sp.y[sp.tr])
    return model


def select_constrained(rows: list[dict], recall_target: float, spec_floor: float) -> dict | None:
    """达标前提下最省题；并列取召回高、特异度高者。"""
    feasible = []
    for r in rows:
        rec = r.get("recall", r.get("sensitivity"))
        spec = r.get("specificity")
        if rec is None or spec is None:
            continue
        if rec >= recall_target and spec >= spec_floor:
            feasible.append(r)
    if not feasible:
        return None
    feasible.sort(key=lambda r: (r["cost_mean"], -r["recall"], -r["specificity"]))
    return feasible[0]


def _row(k: int, thr: float, y: np.ndarray, pred: np.ndarray, cost) -> dict:
    m = binary_metrics(y, pred)
    it = item_stats(cost)
    return {
        "k": int(k),
        "thr": float(thr),
        "cost_mean": it["items_mean"],
        "cost_median": it["items_median"],
        "cost_p90": it["items_p90"],
        "recall": m["sensitivity"],
        "specificity": m["specificity"],
        "balanced_accuracy": m["balanced_accuracy"],
        "tp": m["tp"],
        "fp": m["fp"],
        "tn": m["tn"],
        "fn": m["fn"],
    }


def sweep_fixed_lr(
    sp,
    order: list[int],
    seed: int = 0,
    ks=K_GRID,
    thrs=THR_GRID,
) -> list[dict]:
    """val 上枚举 (K, thr)。每个 K 只拟合一次模型。"""
    rows = []
    for k in ks:
        model = fit_final_fixed(sp, order, k, seed)
        cols = fixed_cols(order, k)
        proba = model.predict_proba(sp.X[sp.va][:, cols])[:, 1]
        cost = np.full(len(sp.va), float(k))
        for t in thrs:
            rows.append(_row(k, t, sp.y[sp.va], (proba >= t).astype(int), cost))
    return rows


def sweep_fixed_trajectory(
    FS: np.ndarray,
    y: np.ndarray,
    ks=K_GRID,
    thrs=THR_GRID,
) -> list[dict]:
    """固定题序 + 遮蔽轨迹：直接取 FS[:, K] 作为「答完 K 题」的概率。"""
    rows = []
    for k in ks:
        proba = FS[:, k]
        cost = np.full(len(y), float(k))
        for t in thrs:
            rows.append(_row(k, t, y, (proba >= t).astype(int), cost))
    return rows


def eval_fixed_on_test(
    sp,
    order: list[int],
    k: int,
    thr: float,
    seed: int = 0,
) -> dict:
    model = fit_final_fixed(sp, order, k, seed)
    cols = fixed_cols(order, k)
    proba = model.predict_proba(sp.X[sp.te][:, cols])[:, 1]
    cost = np.full(len(sp.te), float(k))
    return _row(k, thr, sp.y[sp.te], (proba >= thr).astype(int), cost)


def eval_fixed_trajectory_on_test(FS: np.ndarray, y: np.ndarray, k: int, thr: float) -> dict:
    cost = np.full(len(y), float(k))
    return _row(k, thr, y, (FS[:, k] >= thr).astype(int), cost)


def sweep_dynamic(
    PS: np.ndarray,
    y: np.ndarray,
    mode: str = "S3",
    budgets=None,
    thrs=None,
) -> list[dict]:
    """动态选题 + 早停：直接复用 p21 的扫描实现，不新写停止语义。"""
    from p21.policy_eval import sweep_policy

    from .config import BUDGET_GRID, HI_GRID, LO_GRID

    return sweep_policy(
        PS,
        y,
        mode,
        BUDGET_GRID if budgets is None else budgets,
        HI_GRID,
        LO_GRID,
        THR_GRID if thrs is None else thrs,
    )


def eval_dynamic_on_test(PS: np.ndarray, y: np.ndarray, cfg: dict) -> dict:
    from p21.stop_semantics import apply_stop, rule_from_dict

    cost, pred, _ = apply_stop(PS, rule_from_dict(cfg))
    m = binary_metrics(y, pred)
    it = item_stats(cost)
    return {
        "k": int(cfg["max_items"]),
        "thr": float(cfg["thr"]),
        "hi": float(cfg["hi"]),
        "lo": float(cfg["lo"]),
        "mode": cfg["mode"],
        "max_items": int(cfg["max_items"]),
        "cost_mean": it["items_mean"],
        "cost_median": it["items_median"],
        "cost_p90": it["items_p90"],
        "recall": m["sensitivity"],
        "specificity": m["specificity"],
        "balanced_accuracy": m["balanced_accuracy"],
        "tp": m["tp"],
        "fp": m["fp"],
        "tn": m["tn"],
        "fn": m["fn"],
    }
