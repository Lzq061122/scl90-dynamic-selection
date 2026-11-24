"""实验管线：划分、模型、轨迹缓存、操作方法评价。

本模块把所有“方法 × 种子”的公共步骤集中起来，保证 C0 与 C1 使用**同一批**
轨迹与同一套选参规则；否则两章数字不可比。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import Dataset, frozen_split, split_indices
from .engine import (
    StopRule,
    apply_stop,
    continue_from_state,
    generate_trajectories,
)
from .metrics import binary_metrics
from .models import MaskedModel, fit_model
from .orders import (
    AssociationTables,
    EigSelector,
    fixed_plan,
    greedy_order,
    l1_order,
    natural_order,
    random_orders,
)

KMAX = 40


# --------------------------------------------------------------------------
# 方法定义（预先声明，见 EXPERIMENT_SPEC.md）
# --------------------------------------------------------------------------
METHODS: dict[str, dict] = {
    "fixed_short_l1": {"strategy": "l1_order", "stop": "S0", "family": "固定短表"},
    "fixed_natural": {"strategy": "natural", "stop": "S0", "family": "固定短表"},
    "fixed_greedy_stop": {"strategy": "greedy_order", "stop": "S3", "family": "固定Greedy+早停"},
    "eig_no_stop": {"strategy": "eig_dynamic", "stop": "S0", "family": "EIG动态、不早停"},
    "eig_stop": {"strategy": "eig_dynamic", "stop": "S3", "family": "EIG动态+早停"},
    "random_stop": {"strategy": "random_order", "stop": "S3", "family": "随机序+早停"},
}

HISTORICAL_RULE = dict(mode="S3", max_items=20, hi=0.60, lo=0.05, thr=0.35, min_items=0)

HI_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98)
LO_GRID = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
THR_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
MIN_ITEMS_GRID = (1, 2, 3, 4)


# --------------------------------------------------------------------------
# 划分与模型
# --------------------------------------------------------------------------
@dataclass
class SeedContext:
    seed: int
    split: np.ndarray
    idx: dict
    model: MaskedModel
    tables: AssociationTables
    orders: dict


def build_context(ds: Dataset, seed: int, use_order_cache: bool = True) -> SeedContext:
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), seed)
    idx = split_indices(split)
    model = fit_model("hgb", ds.X[idx["train"]], ds.y[idx["train"]], seed)
    tables = AssociationTables(ds.X[idx["train"]])

    C.ensure_dirs()
    cache_file = C.CACHE_DIR / f"orders_{seed}.json"
    orders: dict = {}
    if use_order_cache and cache_file.exists():
        with open(cache_file, encoding="utf-8") as fh:
            payload = json.load(fh)
        orders["l1_order"] = payload["l1_order"]
        orders["greedy_order"] = payload["greedy_order"]
        orders["greedy_history"] = payload["greedy_history"]
    else:
        orders["natural"] = natural_order()
        l1, _ = l1_order(
            ds.X[idx["train"]], ds.y[idx["train"]], ds.X[idx["val"]], ds.y[idx["val"]]
        )
        orders["l1_order"] = l1
        g, hist = greedy_order(ds.X[idx["train"]], ds.y[idx["train"]], KMAX, seed)
        orders["greedy_order"] = g
        orders["greedy_history"] = hist
        with open(cache_file, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seed": seed,
                    "l1_order": l1,
                    "greedy_order": g,
                    "greedy_history": hist,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
    orders.setdefault("natural", natural_order())
    return SeedContext(seed=seed, split=split, idx=idx, model=model, tables=tables, orders=orders)


def _cache_key(seed: int, strategy: str, kmax: int, pool: int, tag: str = "") -> str:
    raw = f"v1|{seed}|{strategy}|{kmax}|{pool}|{tag}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def get_trajectories(
    ctx: SeedContext,
    ds: Dataset,
    split_name: str,
    strategy: str,
    kmax: int = KMAX,
    use_cache: bool = True,
) -> dict:
    """生成（或读取缓存）某策略在某集合上的概率轨迹。"""
    C.ensure_dirs()
    path = C.CACHE_DIR / f"{_cache_key(ctx.seed, strategy, kmax, C.CANDIDATE_POOL)}_{split_name}.npz"
    if use_cache and path.exists():
        z = np.load(path)
        return {"PS": z["PS"], "items": z["items"]}

    rows = ctx.idx[split_name]
    X = ds.X[rows]
    if strategy == "eig_dynamic":
        selector = EigSelector(ctx.tables, pool=C.CANDIDATE_POOL)
        out = generate_trajectories(ctx.model, X, strategy, kmax, selector=selector)
    elif strategy == "random_order":
        plan = random_orders(len(X), kmax, ctx.seed)
        out = generate_trajectories(ctx.model, X, strategy, kmax, plan=plan)
    else:
        plan = fixed_plan(ctx.orders[strategy], len(X), kmax)
        out = generate_trajectories(ctx.model, X, strategy, kmax, plan=plan)

    np.savez_compressed(path, PS=out["PS"], items=out["items"])
    return out


# --------------------------------------------------------------------------
# 停止规则选择
# --------------------------------------------------------------------------
def select_operating_point(
    PS_val: np.ndarray,
    y_val: np.ndarray,
    stop_mode: str,
    budgets=C.BUDGETS,
    recall_target: float = C.RECALL_TARGET,
    spec_floor: float = C.SPEC_FLOOR,
) -> dict:
    """在验证集上选择操作点（预先声明的字典序规则）。

    S0（不早停）：扫 (K, thr)，可行域内取平均题量最小者。
    S3（双向早停）：扫 (K, min_items, hi, lo, thr)，同样口径。

    为了效率，先固定 (K, min_items, hi, lo) 求出成本与停止概率，再一次性
    评价所有 thr——thr 只影响预算点的判定，不改变成本。
    """
    y_val = np.asarray(y_val).astype(int)
    n = len(y_val)
    k_total = PS_val.shape[1] - 1
    rows = np.arange(n)

    if stop_mode == "S0":
        cand = []
        for budget in budgets:
            if budget > k_total:
                continue
            p = PS_val[:, budget]
            for thr in THR_GRID:
                pred = (p >= thr).astype(np.int8)
                m = binary_metrics(y_val, pred)
                cand.append(
                    {
                        "mode": "S0",
                        "max_items": budget,
                        "min_items": 0,
                        "hi": float("nan"),
                        "lo": float("nan"),
                        "thr": thr,
                        "cost_mean": float(budget),
                        "recall": m["recall"],
                        "specificity": m["specificity"],
                    }
                )
    else:
        cand = []
        for budget in budgets:
            if budget > k_total:
                continue
            for min_items in MIN_ITEMS_GRID:
                if min_items > budget:
                    continue
                for hi in HI_GRID:
                    for lo in LO_GRID:
                        if lo >= hi:
                            continue
                        rule = StopRule(
                            mode="S3",
                            max_items=budget,
                            hi=hi,
                            lo=lo,
                            thr=0.5,
                            min_items=min_items,
                        )
                        out = apply_stop(PS_val, rule, k_total=budget)
                        cost = out["cost"]
                        p_stop = PS_val[rows, cost]
                        cmean = float(cost.mean())
                        for thr in THR_GRID:
                            # p21 语义：提前判阳/判阴直接决定标签；预算点才看 thr
                            pred = np.where(
                                out["reason"] == 2,
                                np.int8(1),
                                np.where(
                                    out["reason"] == 3,
                                    np.int8(0),
                                    (p_stop >= thr).astype(np.int8),
                                ),
                            ).astype(np.int8)
                            m = binary_metrics(y_val, pred)
                            cand.append(
                                {
                                    "mode": "S3",
                                    "max_items": budget,
                                    "min_items": min_items,
                                    "hi": hi,
                                    "lo": lo,
                                    "thr": thr,
                                    "cost_mean": cmean,
                                    "recall": m["recall"],
                                    "specificity": m["specificity"],
                                }
                            )

    df = pd.DataFrame(cand)
    df["shortfall"] = np.maximum(0.0, recall_target - df["recall"])
    df["feasible"] = (df["recall"] >= recall_target) & (df["specificity"] >= spec_floor)
    feas = df[df["feasible"]]
    if len(feas):
        best = feas.sort_values(
            ["cost_mean", "recall", "specificity"], ascending=[True, False, False]
        ).iloc[0]
        reason = "feasible_min_cost"
    else:
        best = df.sort_values(
            ["shortfall", "cost_mean", "specificity"], ascending=[True, True, False]
        ).iloc[0]
        reason = "infeasible_min_shortfall"
    out = best.to_dict()
    out["selection_reason"] = reason
    out["n_candidates"] = int(len(df))
    out["n_feasible"] = int(df["feasible"].sum())
    return out


def rule_from_row(row: dict) -> StopRule:
    mode = str(row.get("mode", "S3"))
    if mode == "S0":
        return StopRule(mode="S0", max_items=int(row["max_items"]), thr=float(row["thr"]))
    return StopRule(
        mode="S3",
        max_items=int(row["max_items"]),
        hi=float(row["hi"]),
        lo=float(row["lo"]),
        thr=float(row["thr"]),
        min_items=int(row["min_items"]),
    )


def select_threshold_only(
    PS_val: np.ndarray,
    y_val: np.ndarray,
    budget: int,
    recall_target: float = C.RECALL_TARGET,
    spec_floor: float = C.SPEC_FLOOR,
) -> dict:
    """固定预算（不早停）下只选阈值：可行域内取平衡准确率最高者。"""
    y_val = np.asarray(y_val).astype(int)
    p = np.asarray(PS_val)[:, budget]
    cand = []
    for thr in THR_GRID:
        pred = (p >= thr).astype(np.int8)
        m = binary_metrics(y_val, pred)
        cand.append(
            {
                "max_items": budget,
                "thr": thr,
                "recall": m["recall"],
                "specificity": m["specificity"],
                "balanced_accuracy": m["balanced_accuracy"],
            }
        )
    df = pd.DataFrame(cand)
    df["shortfall"] = np.maximum(0.0, recall_target - df["recall"])
    df["feasible"] = (df["recall"] >= recall_target) & (df["specificity"] >= spec_floor)
    feas = df[df["feasible"]]
    if len(feas):
        best = feas.sort_values(["balanced_accuracy", "recall"], ascending=False).iloc[0]
        reason = "feasible_max_balanced_accuracy"
    else:
        best = df.sort_values(
            ["shortfall", "balanced_accuracy"], ascending=[True, False]
        ).iloc[0]
        reason = "infeasible_min_shortfall"
    out = best.to_dict()
    out["selection_reason"] = reason
    out["n_feasible"] = int(df["feasible"].sum())
    return out


def evaluate_on_test(PS: np.ndarray, rule: StopRule) -> dict:
    return apply_stop(PS, rule, k_total=PS.shape[1] - 1)


# --------------------------------------------------------------------------
# 早停反事实
# --------------------------------------------------------------------------
def counterfactual_continue(
    ctx: SeedContext,
    ds: Dataset,
    traj_test: dict,
    rule: StopRule,
    subset_mask: np.ndarray,
    kmax: int = KMAX,
) -> dict:
    """对指定子集：保留停止状态，关闭提前判阴后继续提问。"""
    rows = np.where(subset_mask)[0]
    return continue_from_state(
        ctx.model,
        ds.X[ctx.idx["test"]],
        rows,
        traj_test["items"],
        np.asarray(apply_stop(traj_test["PS"], rule, k_total=rule.max_items)["cost"]),
        EigSelector(ctx.tables, pool=C.CANDIDATE_POOL),
        kmax - rule.max_items,
        hi=rule.hi,
        thr=rule.thr,
    )
